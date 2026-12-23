---
title: >-
  [Paper Note] Riemannian Newton Methods with Statistical Inference
description: >-
  [ICLR 2027][Optimization & Theory][Riemannian Newton] Online statistical inference for Polyak-Ruppert averages of inexact Riemannian Newton iterates, separating fresh-solver covariance inflation from predictable preconditioner cancellation.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Riemannian Newton
  - Statistical Inference
  - Polyak-Ruppert Averaging
date: 2026-12-19
content_hash: 7807e13a6146dcfd
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/) for clean math rendering, diagrams, and cross-venue search.

# Riemannian Newton Methods with Statistical Inference

**Conference**: ICLR 2027  
**arXiv**: [2611.00949](https://arxiv.org/abs/2611.00949)  
**OpenReview**: [https://openreview.net/forum?id=gDRLZbhBji](https://openreview.net/forum?id=gDRLZbhBji)  
**Area**: Optimization & Theory  
**Keywords**: Riemannian Newton methods, statistical inference, Polyak-Ruppert averaging, randomized linear solvers, online covariance estimation  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/](https://en.papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/)  

## TL;DR
This paper develops a local asymptotic theory and one-pass online statistical inference framework for Polyak-Ruppert averages of inexact randomized Newton iterates on Riemannian manifolds, characterizing fresh-solver covariance inflation, an exact $1/m$ replication reduction law, and predictable preconditioner cancellation while achieving faster finite-sample convergence and valid Wald coverage over RSGD on ill-conditioned problems.

## Background & Motivation
Parameters such as directional means, covariance centers, and principal subspaces carry intrinsic geometry and are naturally estimated by solving estimating equations or optimization problems on Riemannian manifolds. While Riemannian stochastic gradient descent (RSGD) paired with Polyak-Ruppert averaging converts slow iterate sequences into regular $\sqrt{n}$-asymptotically normal estimators, ill-conditioned curvature forces first-order methods to use small step caps dictated by the stiffest direction. As a result, initialization bias decays slowly across finite sample windows, inflating estimation error and severely distorting confidence-region coverage.

Preconditioning with an estimated Hessian and solving the Newton system via randomized sketching (such as sketch-and-project) or fixed-budget iterative solvers addresses ill-conditioning at lower computational cost. Yet computational randomness alters statistical inference differently depending on when it enters: an operator built solely from past history (a predictable gain) cancels from the first-order asymptotic law via summation by parts if its one-step variation is sufficiently slow, whereas a solver drawn with a fresh random seed at the current iteration multiplies the current stochastic score to form the martingale innovation itself. Applying the classical score-sandwich covariance in the fresh-solver regime discards genuine solver sampling variation and causes systematic undercoverage, showing that a solver's optimization accuracy alone does not determine the inferential law of the averaged estimator.

To resolve this, the paper analyzes averaged randomized Newton procedures on finite-dimensional Riemannian manifolds inside a unified reference tangent space that separates observation noise, solver randomization, and accumulated implementation discrepancies. **Core idea: establish a common-tangent influence representation that tracks the online Welford covariance of implemented update directions under fresh randomized solves to capture $1/m$-reducible solver variance inflation, while switching to raw-score sandwich tracking under slowly varying predictable preconditioners, yielding asymptotically valid one-pass Wald inference without requiring solver randomness to vanish.**

## Method

### Overall Architecture
The procedure targets a root $x_\star$ of a population tangent field $G(x)$ on a $d$-dimensional Riemannian manifold $\mathcal{M}$ (for optimization, $G = \operatorname{grad} F$), using a generic $C^2$ retraction $R$ and frame-induced isometries $\mathcal{T}_{x\to y} = \mathfrak{e}_y \mathfrak{e}_x^*$ that identify tangent vectors without requiring knowledge of $x_\star$ or Levi-Civita parallel transport. Fixing a public anchor $a \in U$, each iteration constructs either a fresh randomized solver or a predictable preconditioner $P_{k+1}$ from safeguarded curvature history, applies it to the current stochastic score $\widehat{G}_{k+1}(x_k)$, and updates $x_{k+1}$ through step-size capping and localization. Simultaneously, the algorithm maintains an online Polyak-Ruppert average $\bar{x}_n$, a spectrally clipped derivative mean $\widehat{\mathrm{H}}_n^a$, and a regime-specific Welford covariance accumulator in $T_a\mathcal{M}$, transporting the final covariance to $T_{\bar{x}_n}\mathcal{M}$ to form joint Wald regions or scalar confidence intervals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming observation & state<br/>iterate x_k + anchor Hessian mean"] --> B["Dual-regime preconditioning & Newton update<br/>fresh randomized solver P_{k+1} or predictable gain"]
    B --> C["Manifold averaging & tangent transport<br/>update anchor/recursive average x̄_n & safeguarded Ĥ_n^a"]
    C -->|fresh independent solves| D["Implemented-direction covariance tracking<br/>accumulate actual directions D_{k+1} & mean solver P̂_n^a"]
    C -->|slowly varying predictable gain| E["Raw-score covariance tracking<br/>accumulate raw scores Ĝ_{k+1}(x_k)"]
    D --> F["One-pass Wald statistical inference<br/>build confidence region or bias-corrected center x̄_n^bc"]
    E --> F
```

### Key Designs

**1. Dual-regime preconditioning and Newton update: separating curvature conditioning from two sources of computational randomness**

In ill-conditioned manifold problems, RSGD suffers from slow worst-direction contraction governed by $\kappa(\mathrm{H})$, leaving large initialization transients over finite horizons. Through a local noiseless quadratic analysis (Proposition 3.5), the paper shows that for a self-adjoint positive-definite preconditioner $\mathrm{P}$, the optimal worst-direction contraction factor in the $\mathrm{P}^{-1}$ energy norm is $(\kappa_{\mathrm{P}}-1)/(\kappa_{\mathrm{P}}+1)$, where $\kappa_{\mathrm{P}}$ is the condition number of $\mathrm{P}^{1/2}\mathrm{H}\mathrm{P}^{1/2}$; exact Newton scaling lowers $\kappa_{\mathrm{P}}$ to $1$ and removes linearized deterministic error in one unit step. At each step, the algorithm transports the spectrally safeguarded anchor Hessian $\widehat{\mathrm{H}}_k^a$ to $T_{x_k}\mathcal{M}$ and follows one of two branches: under fresh solves, it averages $m_k$ conditionally independent zero-start linear-solver replicas (such as fixed-budget rank-one sketch-and-project) drawn independently of the current observation to form $P_{k+1}$; under predictable preconditioning, it uses an invertible $\mathcal{F}_k$-measurable operator such as the exact inverse of the transported Hessian estimate. After adding any inner solver error, applying radial step clipping, and passing through a localization map $\mathcal{L}$ to obtain $x_{k+1} = \mathcal{L}(R_{x_k}[-\eta_{k+1} D_{k+1}^{\mathrm{cap}}])$, the actual implemented direction $D_{k+1} = -\eta_{k+1}^{-1} R_{x_k}^{-1}(x_{k+1})$ is recorded for inference.

**2. Manifold averaging and tangent transport: isolating noise, randomization, and accumulated bias in a common tangent chart**

To handle manifold curvature without restricting to exact exponential maps or parallel transport, the framework maps all tangent vectors and operators via $\mathcal{T}_{x\to y}$ into a fixed public anchor chart (and into $E = T_{x_\star}\mathcal{M}$ for theory). Online averaging supports both fixed-anchor chart averaging $\bar{x}_k^a = R_a(k^{-1}\sum_{t=1}^k R_a^{-1}(x_t))$ and recursive Riemannian averaging, which share the same first-order $\sqrt{n}$ limit and permit restarting reporting accumulators after a proportional burn-in without altering asymptotic validity. Dividing the reference-space coordinate recursion by step size $\eta_k = \eta_0 k^{-\alpha}$ ($\alpha \in (1/2, 1)$) and summing by parts yields the local influence representation (Theorem 3.1): when accumulated conditional implementation bias satisfies $n^{-1/2}\sum_{k<n}\beta_{k+1} \xrightarrow{p} b$, the averaged estimator obeys

$$\sqrt{n}\,R_{x_\star}^{-1}(\bar{x}_n) = -\mathrm{A}^{-1}\frac{1}{\sqrt{n}}\sum_{k=1}^n \zeta_k - \mathrm{A}^{-1}b + o_p(1) \xrightarrow{d} N_E(-\mathrm{A}^{-1}b,\; \mathrm{V}), \qquad \mathrm{V} = \mathrm{A}^{-1}\mathrm{Q}(\mathrm{A}^{*-1}),$$

where $\mathrm{A} = \bar{\mathrm{P}}\mathrm{H}$ is the mean drift and $\zeta_k = \widetilde{\mathrm{P}}_k \xi_k - b_k^\xi$ is the centered solver-score product. This expansion shows directly that accumulated bias shifts the limiting distribution and that current-step solver randomness persists inside the limiting covariance $\mathrm{V}$.

**3. Implemented-direction covariance tracking and the $1/m$ replication law: retaining fresh-solver sampling variation**

Conventional stochastic approximation inference constructs confidence sets from the score sandwich $\mathrm{V}_{\mathrm{sand}} = \mathrm{H}^{-1}\mathrm{S}(\mathrm{H}^{*-1})$, but when the current solver $\widetilde{\mathrm{P}}$ is randomized independently of the target score $\xi$, Theorem 3.4 decomposes the product covariance as $\mathrm{Q} = \bar{\mathrm{P}}\mathrm{S}\bar{\mathrm{P}}^* + \mathrm{R}$, adding a positive-semidefinite solver inflation term to the limiting covariance:

$$\mathrm{V} = \mathrm{V}_{\mathrm{sand}} + \mathrm{H}^{-1}\bar{\mathrm{P}}^{-1}\mathbb{E}\{(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})\mathrm{S}(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})^*\}(\bar{\mathrm{P}}^{*-1})(\mathrm{H}^{*-1}).$$

This extra term vanishes if and only if $(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})\mathrm{S}^{1/2}=0$ almost surely, and averaging $m$ conditionally independent solver replicas divides it exactly by $m$, yielding strict Loewner and contrastwise variance ordering. Consequently, the fresh-solver branch feeds transported implemented directions $Y_{k+1} = \mathcal{T}_{x_k\to a} D_{k+1}$ into the Welford accumulator to estimate $\widehat{\mathrm{Q}}_n^a = \mathrm{W}_n/n$, tracks the empirical mean solver $\widehat{\mathrm{P}}_n^a$ to form $\widehat{\mathrm{A}}_n^a = \widehat{\mathrm{P}}_n^a \widehat{\mathrm{H}}_n^a$, and computes the consistent one-pass covariance $\widehat{\mathrm{V}}_n^a = (\widehat{\mathrm{A}}_n^a)^{-1}\widehat{\mathrm{Q}}_n^a((\widehat{\mathrm{A}}_n^a)^{*-1})$ using $O(d^2)$ memory.

**4. Raw-score covariance tracking and one-pass Wald inference: predictable gain cancellation and tangent bias correction**

When preconditioning instead uses a predictable invertible operator $\mathrm{C}_k$ whose inverse $\mathrm{M}_k = \mathrm{C}_k^{-1}$ varies slowly enough (for instance, $\|\mathrm{C}_k^{-1}-\mathrm{C}_{k-1}^{-1}\|_{L^2(\mathrm{op})} = O(k^{-\beta})$ with $\beta > (1+\alpha)/2$), Theorem 3.6 proves via inverse-gain summation by parts that $\mathrm{C}_k$ cancels completely from the first-order limit even if $\mathrm{C}_k$ has no deterministic limit, recovering the classical score-sandwich covariance $\mathrm{V}_{\mathrm{sand}}$. In this regime, the algorithm switches the Welford input to the raw transported score $\mathcal{T}_{x_k\to a}\widehat{G}_{k+1}(x_k)$ and reports $(\widehat{\mathrm{H}}_n^a)^{-1}\widehat{\mathrm{S}}_n^a((\widehat{\mathrm{H}}_n^a)^{*-1})$. Finally, transporting the anchor covariance to $T_{\bar{x}_n}\mathcal{M}$ yields asymptotically valid joint Wald regions $\mathcal{C}_{n,1-\gamma}$; whenever a non-zero local bias $b_a$ admits a consistent estimator $\widehat{b}_n^a \xrightarrow{p} b_a$, an explicit tangent correction $\bar{x}_n^{\mathrm{bc}} = R_{\bar{x}_n}[n^{-1/2}\mathcal{T}_{a\to \bar{x}_n}(\widehat{\mathrm{A}}_n^a)^{-1}\widehat{b}_n^a]$ removes the noncentral chi-squared shift and restores nominal $1-\gamma$ coverage.

## Key Experimental Results

### Main Results
The primary simulation evaluates RSGD, exact Newton, and the proposed randomized Newton method ($m=4$ independent coordinate sketch-and-project solves) on the product torus $\mathbb{S}^1 \times \mathbb{S}^1$ across condition numbers $\kappa \in \{1, 30, 300\}$ and horizons $n \in \{256, 1024, 4096\}$ (500 paired replications per cell, $7n/8$ retained iterates after burn-in, nominal 95% joint Wald coverage).

| Condition $\kappa$ | Sample Size $n$ | RSGD Cov. (%) / RMSE ($\times 10^3$) | Ours ($m=4$) Cov. (%) / RMSE ($\times 10^3$) | Exact Newton Cov. (%) / RMSE ($\times 10^3$) |
|---|---|---|---|---|
| 1 | 256 | 95.8 / 18.99 | 95.2 / 21.00 | 95.8 / 18.99 |
| 1 | 4096 | 96.2 / 4.63 | 94.4 / 5.38 | 96.2 / 4.63 |
| 30 | 256 | 75.4 / 29.60 | 96.4 / 21.60 | 96.6 / 18.85 |
| 30 | 4096 | 95.4 / 4.67 | 93.2 / 5.53 | 95.8 / 4.66 |
| 300 | 256 | 0.0 / 347.57 | 95.4 / 20.68 | 95.8 / 18.88 |
| 300 | 1024 | 0.0 / 114.03 | 94.8 / 10.86 | 95.4 / 9.65 |
| 300 | 4096 | 41.2 / 9.55 | 96.2 / 5.25 | 95.4 / 4.70 |

### Ablation Study
The table below isolates the covariance-estimator ablation on the same randomized Newton estimator ($m=1$)—comparing implemented-direction covariance against the score-only counterfactual—together with solver replication across $m \in \{1, 4, 16\}$ (geodesic RMSE $\times 10^3$, 500 replications).

| Config ($\kappa, n$) | Direction Cov. (%, $m=1$) | Score-only Cov. (%, $m=1$) | RMSE ($m=1$) | RMSE ($m=4$) | RMSE ($m=16$) |
|---|---|---|---|---|---|
| $\kappa=1, n=256$ | 95.8 | 76.2 | 27.01 | 21.00 | 19.57 |
| $\kappa=1, n=4096$ | 95.6 | 80.0 | 6.61 | 5.38 | 4.85 |
| $\kappa=30, n=256$ | 95.4 | 78.4 | 26.94 | 21.60 | 19.21 |
| $\kappa=30, n=4096$ | 95.4 | 77.8 | 6.62 | 5.53 | 4.81 |
| $\kappa=300, n=256$ | 94.4 | 79.0 | 27.19 | 20.68 | 19.29 |
| $\kappa=300, n=4096$ | 93.4 | 74.0 | 6.88 | 5.25 | 4.80 |

As a real-data geometric illustration, Appendix A.3 applies the Grassmann streaming principal-subspace specialization to the Wisconsin Diagnostic Breast Cancer dataset (569 records, 30 continuous features; 169 for calibration, 400 streamed with a 50-step burn-in). Pointwise 95% delta-method intervals using implemented-direction covariance show that the leading rank-one projector concentrates mass on boundary irregularity (0.455, [0.390, 0.521]) and size (0.392, [0.254, 0.530]), whereas texture contributes little (0.023, [0.005, 0.041]).

### Key Findings
- **Newton conditioning sharply shortens ill-conditioned transients**: At $\kappa=300$, RSGD's $1/\kappa$ step cap protects the stiff coordinate but slows initial error decay along the flat coordinate, yielding 0.0% coverage at $n=256, 1024$ and only 41.2% at $n=4096$; the proposed method ($m=4$) maintains 94.8%–96.2% coverage throughout with RMSE close to exact Newton.
- **Omitting solver variation produces persistent undercoverage that larger sample sizes cannot fix**: At $m=1$, studentizing by the score sandwich alone yields 74.0%–80.0% coverage across all $n$, closely matching the theoretical benchmark $1 - 0.05^{m/(m+1)} = 77.6\%$; switching to implemented-direction covariance immediately restores 93.0%–95.8% coverage.
- **Solver replication verifies the $1/m$ variance law alongside a compute tradeoff**: Raising $m$ from 1 to 4 and 16 monotonically reduces RMSE toward exact Newton (e.g., 6.88 → 5.25 → 4.80 vs. 4.70 at $\kappa=300, n=4096$). Because the 2D diagonal exact solve is trivial, serial wall-clock time per path is higher for the randomized solver (0.104 ms for $m=4$ vs. 0.045 ms for exact Newton at $n=256$), indicating that the practical advantage lies in sample-budget efficiency and higher-dimensional settings where exact inversion is costly.

## Highlights & Insights
- **Temporal distinction unifies two randomized preconditioning regimes**: Separating current-step independent solver randomization (which enters the martingale innovation and requires direction-based covariance) from slowly varying predictable gains (which cancel via summation by parts and recover score-based inference) clarifies why neither predictability alone nor optimization convergence implies a valid averaged CLT.
- **Generic $C^2$ retractions and public anchor frames decouple geometry from statistical tracking**: Avoiding exact exponential maps and Levi-Civita parallel transport enables a single-pass $O(d^2)$-memory inference routine that unifies intrinsic Fréchet means, affine-invariant covariance centers, and Grassmann principal subspaces.
- **Conditional product centering and explicit tangent debiasing**: Showing that $\sqrt{n}$ unbiasedness depends on $\mathbb{E}(\widetilde{\mathrm{P}}_{k+1}\xi_{k+1}\mid \mathcal{F}_k)$ rather than separate unbiasedness—and providing a computable tangent bias correction $\bar{x}_n^{\mathrm{bc}}$—offers a reusable blueprint for streaming inference under clipping, early stopping, or coupled solver noise.

## Limitations & Future Work
- **Local invariant basin and independent-stream assumptions**: The theorems assume trajectories remain almost surely inside a local normal neighborhood $U$ of $x_\star$ under martingale-difference scores; the authors explicitly leave dependent data streams and residual-adaptive stopping solvers to future work.
- **Mean-solver estimation and $O(d^2)$ memory**: Full fresh-solver covariance estimation requires access to a consistent mean-solver estimator $\widehat{\mathrm{P}}_n^a$ rather than only matrix-vector products, along with storing $d\times d$ operators; matrix-free or contrast-specific tracking is needed for high-dimensional manifolds.
- **Linearized geometry in the main simulation**: Because the product-torus benchmark stays inside an invariant angular rectangle where transport is the identity and updates are linear, it cleanly isolates conditioning and solver variance but does not stress-test strong nonzero curvature, nonlinear retraction remainders, or high-dimensional non-diagonal Hessians.

## Related Work & Insights
- **vs Tripuraneni et al. (2018)**: That work proves an averaged CLT for first-order RSGD under coupled geometric and state-rate conditions; this paper extends averaged manifold inference to inexact second-order Newton methods and general estimating equations while keeping generic $C^2$ retractions and cleanly decoupling state rates from geometric remainders.
- **vs Du et al. (2025, 2026) / Na & Mahoney (2025) / Kuang et al. (2026)**: Recent Euclidean sketched-Newton and sketched-SQP inference studies largely focus on last-iterate limits or random-scaling studentizers; this paper complements them on Riemannian manifolds by modeling tangent-space solver-score products, complete implementation discrepancies, and one-pass implemented-direction covariance estimation.
- **vs An & Huo (2026a, 2026b)**: Their Euclidean inverse-gain decomposition establishes a stabilization threshold for dynamic preconditioning; this paper embeds the corresponding predictable-cancellation branch into a coherent local tangent representation alongside the fresh-solver inflation regime.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharply characterizes the dual statistical regimes of fresh-solver covariance inflation and predictable-gain cancellation for averaged Riemannian Newton methods.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Clean product-torus simulations and a WDBC streaming PCA illustration validate the theory well, though high-dimensional curved manifolds with non-diagonal Hessians are not extensively tested.
- Writing Quality: ⭐⭐⭐⭐☆ Tightly structured main text with clear separation of assumptions and theorems, backed by thorough proofs and geometric applications in the appendix.
- Value: ⭐⭐⭐⭐☆ Establishes a solid online uncertainty-quantification foundation for second-order stochastic manifold optimization and randomized linear-algebra solvers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[ICLR 2026\] Adaptive gradient descent on Riemannian manifolds and its applications to Gaussian variational inference](../../ICLR2026/optimization/adaptive_gradient_descent_on_riemannian_manifolds_and_its_applications_to_gaussi.md)

</div>

<!-- RELATED:END -->
