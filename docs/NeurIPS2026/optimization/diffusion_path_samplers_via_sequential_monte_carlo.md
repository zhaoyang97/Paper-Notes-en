---
title: >-
  [Paper Note] Diffusion Path Samplers via Sequential Monte Carlo
description: >-
  [NeurIPS 2026][Optimization & Theory][Sequential Monte Carlo] A training-free diffusion path sampling framework using SMC to track auxiliary posterior distributions with optimal control variates for high-dimensional targets.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Sequential Monte Carlo
  - Diffusion Models
  - Score Estimation
date: 2026-10-29
content_hash: f9b3e62e41bc44c9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion Path Samplers via Sequential Monte Carlo

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21951](https://arxiv.org/abs/2601.21951)  
**Paper**: [https://arxiv.org/abs/2601.21951](https://arxiv.org/abs/2601.21951)  
**Area**: Optimization  
**Keywords**: Diffusion path samplers, Sequential Monte Carlo, Score matching, Control variates, Stochastic interpolants  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo/](https://en.papernotes.org/NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo/)  

## TL;DR
Addressing the challenge of sampling from unnormalized target densities, this paper introduces Diffusion Path Sequential Monte Carlo (DPSMC), which leverages SMC to track auxiliary conditional posteriors along diffusion paths, producing unbiased marginal density and variance-reduced score estimates.

## Background & Motivation
Sampling from unnormalized target distributions where the density is known only up to an intractable normalizing constant is a cornerstone problem across Bayesian inference, statistical mechanics, and machine learning. Direct sampling from complex, multimodal, or highly anisotropic geometries is notoriously difficult. A standard remedy is bridging a tractable base distribution and the target via a continuous family of intermediate distributions. However, standard geometric tempering paths (such as those employed in annealed importance sampling, AIS) suffer from severe mass teleportation and the degradation of log-Sobolev inequalities, which drastically hampers cross-mode mixing and inflates variance in multimodal regimes.

Diffusion-based paths have emerged as a mathematically regular alternative inspired by generative diffusion models: under mild regularity conditions, diffusion paths enjoy uniformly bounded functional inequalities and finite action. Nonetheless, simulating reverse diffusion stochastic differential equations (SDEs) or diffusion-annealed Langevin dynamics (DALD) requires continuous access to the time-varying score function $\nabla \log \mu_t(x)$ of the path marginals. Existing Monte Carlo score estimators encounter fundamental bottlenecks: methods like RDMC and SLIPS rely on running inner MCMC chains (e.g., unadjusted Langevin updates) from scratch at every single time step, which creates a non-parallelizable sequential bottleneck and accumulates burn-in errors; zero-order rejection sampling suffers from exponential sample complexity as dimensionality grows; and none of these approaches provide unbiased marginal density estimators suitable for nested SMC or partition function evaluation.

The key insight is that the convolutional structure of diffusion paths naturally induces a smooth, time-evolving posterior distribution $\varrho_{t,x}$ over clean auxiliary variables $Y$. **The core idea is to frame score and marginal density estimation as a sequential Monte Carlo (SMC) tracking problem over the auxiliary conditional posteriors, coupled with analytically optimal control-variate schedules and action-minimizing path designs to deliver a highly parallelizable, training-free sampler with non-asymptotic convergence guarantees.**

## Method

### Overall Architecture
DPSMC decouples and synchronizes the spatial integration of primary particles $X_k$ with the sequential Monte Carlo (SMC) tracking of auxiliary ensembles $\{Y_k^i\}_{i=1}^N$. Over the time discretization $t \in [0, 1]$, primary particles progress according to a diffusion path SDE (Ornstein–Uhlenbeck time-reversal, stochastic interpolants SI, or diffusion-annealed Langevin dynamics DALD). At each time step $t_k$, the SMC sampler propagates auxiliary particles from the previous step via a Metropolis-adjusted Langevin algorithm (MALA) forward kernel, updates particle importance weights using simplified potential ratios, performs adaptive systematic resampling, and evaluates variance-minimized score and unbiased marginal density estimates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial State<br/>Sample primary particles and initialize auxiliary prior"] --> B["Time Progression & Primary SDE Step<br/>OU / SI / DALD discrete integration"]
    B --> C["SMC Auxiliary Propagation<br/>MALA forward kernel and potential weight update"]
    C --> D["Adaptive Resampling<br/>Trigger multinomial selection when ESS falls below threshold"]
    D --> E["Control Variate Score Estimation<br/>MCVSI / MMCVSI variance-minimizing fusion"]
    E -->|Iterate until terminal time t=1| F["Terminal Target Samples & Normalizing Constant Estimate"]
```

### Key Designs

**1. Unbiased Marginal Density and Score Estimation via Feynman-Kac Path Measures: Eliminating MCMC Re-Equilibration**

Unlike prior diffusion samplers that initiate independent MCMC chains at every discrete time step, DPSMC leverages the temporal continuity of the conditional posterior $\varrho_{t_k, X_k}(y) \propto \nu\left(\frac{X_k - \sqrt{\lambda_{t_k}}y}{\sqrt{1-\lambda_{t_k}}}\right) \pi(y)$. By specifying forward MALA kernels $\mathsf{K}_k$ and choosing backward kernels $\mathsf{L}_{k-1}$ as the time-reversals with respect to the invariant target $\rho_k$, the incremental importance weight potential simplifies into a ratio of unnormalized posteriors:
$$G_k(y_{k-1}, y_k) = \frac{\tilde{\rho}_k(y_{k-1})}{\tilde{\rho}_{k-1}(y_{k-1})}$$
Applying the Feynman-Kac path space representation, both the score function and the path marginal density are represented as expectations under the forward kernel measure:
$$\nabla \log \mu_{t_k}(X_k) = \frac{\mathbb{E}\left[\varphi_{k, X_k}(Y_k) \prod_{p=0}^k G_p(Y_{p-1}, Y_p)\right]}{\mathbb{E}\left[\prod_{p=0}^k G_p(Y_{p-1}, Y_p)\right]}, \quad \mu_{t_k}(X_k) = \mathbb{E}\left[\prod_{p=0}^k G_p(Y_{p-1}, Y_p)\right]$$
This formulation allows auxiliary particles to be continuously carried forward across time steps, amortizing sampling cost, eliminating the inner equilibration bottleneck, and yielding an unbiased estimator for $\mu_{t_k}(X_k)$ that can be plugged directly into nested SMC architectures for partition function estimation.

**2. Marginalized Control-Variate Score Identities (MCVSI / MMCVSI): Analytical Variance Minimization**

Standard score identities display complementary boundary pathologies: the Denoising Score Identity (DSI) diverges as $t \to 1$ ($\lambda_t \to 1$), while the Target Score Identity (TSI) blows up as $t \to 0$ ($\lambda_t \to 0$). The paper defines a generalized matrix-weighted score family $\phi_{t,x}^{\mathbf{A}}(y) = \frac{1}{\sqrt{1-\lambda_t}}\mathbf{A} \nabla \log \nu\left(\frac{x-\sqrt{\lambda_t}y}{\sqrt{1-\lambda_t}}\right) + \frac{1}{\sqrt{\lambda_t}}(\mathbf{I}-\mathbf{A})\nabla \log \pi(y)$ and minimizes the expected estimator variance over the marginal path distribution:
$$\mathbf{A}_t^* = \arg\min_{\mathbf{A} \in \mathbb{R}^{d \times d}} \mathbb{E}_{X \sim \mu_t}\left[\mathrm{Var}_{Y \sim \varrho_{t,X}}\left[\phi_{t,X}^{\mathbf{A}}(Y)\right]\right] = \frac{1}{\lambda_t}\mathcal{I}_\pi \left(\frac{1}{1-\lambda_t}\mathcal{I}_\nu + \frac{1}{\lambda_t}\mathcal{I}_\pi\right)^{-1}$$
where $\mathcal{I}_p = \mathbb{E}_p[\nabla \log p(X) \nabla \log p(X)^\top]$ is the score covariance matrix. Crucially, by applying Stein's lemma, the paper establishes the identity $\mathcal{I}_\pi = \mathbb{E}_{X \sim \mu_t}[\mathbb{E}_{Y \sim \varrho_{t,X}}[\nabla \log \pi(Y) \nabla \log \varrho_{t,X}(Y)^\top]]$, enabling the online estimation of $\mathbf{A}_t^*$ using existing auxiliary particles without evaluating extra target gradients. For anisotropic targets, this full-matrix control variate accounts for cross-coordinate covariance mismatches, drastically outperforming scalar weighting.

**3. Action Functional Minimization for Diffusion Paths and Singularity-Free Stochastic Interpolants**

Standard reverse OU processes rely on large time horizons $T$ to approximate a Gaussian base, causing truncation errors. The paper analyzes the curve of probability measures $\mu = (\mu_t)_{t\in[0,1]}$ in Wasserstein space by bounding its action functional $\mathcal{A}(\mu) = \int_0^T |\dot{\mu}|_t^2 \mathrm{d}t \le \int_0^T \left(\frac{\sigma^2 d}{4(1-\lambda_t)} + \frac{\mathbb{E}_\pi[\|X\|^2]}{4\lambda_t}\right) \dot{\lambda}_t^2 \mathrm{d}t$. Solving the Euler-Lagrange equations under matched second moments $\sigma^2 = \mathbb{E}_\pi[\|X\|^2]/d$ yields the analytically optimal schedule as the cosine schedule:
$$\lambda_t^* = \sin^2\left(\frac{\pi t}{2}\right)$$
This schedule paces sampling smoothly, spending more time at the beginning for mode exploration and near the end for fine refinement. Furthermore, combining this schedule with a constant diffusion coefficient $\gamma_t = \sigma^2$ yields the Stochastic Interpolant (SI) dynamics, which removes the singularity at $t=0$ and guarantees exact finite-time transport from a standard Gaussian base without tuning sensitive parameters like $T$ or $\epsilon$.

### Loss & Training
DPSMC is a training-free Monte Carlo sampling algorithm requiring no parameter optimization. Key algorithmic settings include the total number of discretization steps $K=1024$, auxiliary particle budget $N_Y=128$, effective sample size (ESS) threshold $\kappa=0.5$ for adaptive resampling, and step size adaptation for MALA. Auxiliary particles are initialized via $q_0(x) = \mathcal{N}(x; 0, \tilde{\sigma}^2 \min(1, (1-\lambda_0)/\lambda_0)\mathbf{I})$ with $\tilde{\sigma}^2 = R^2 d + \tau^2$ to envelope high-density target regions.

## Key Experimental Results

### Main Results
The method was evaluated on multimodal synthetic targets (GMM40 with 40 random Gaussian components in $d=2$ and $d=50$), geometrically challenging distributions (concentric Rings $d=2$, anisotropic Funnel $d=10$), and real-world Bayesian logistic regression posterior sampling (Ionosphere $d=35$, Sonar $d=61$). On batched GPU hardware, DPSMC reduced sequential evaluation rounds by $32\times$ to $131\times$ compared to prior samplers under identical total energy evaluation budgets.

| Algorithm | Batched Evals (↓) | GMM40 ($d=2$) $\epsilon\text{-}W_2$ (↓) | GMM40 ($d=50$) $\epsilon\text{-}W_2$ (↓) | Rings ($d=2$) $\epsilon\text{-}W_2$ (↓) | Funnel ($d=10$) KS Distance (↓) | Ionosphere ($d=35$) Test Log-LL (↑) | Sonar ($d=61$) Test Log-LL (↑) |
|---|---|---|---|---|---|---|---|
| AIS | 131K | $2.35 \pm 0.41$ | $115.13 \pm 2.98$ | $0.19 \pm 0.01$ | $0.037 \pm 0.003$ | $-87.79 \pm 0.10$ | $-110.94 \pm 0.10$ |
| SMC | 131K | $5.50 \pm 0.22$ | $111.81 \pm 4.84$ | $\mathbf{0.18 \pm 0.01}$ | $0.035 \pm 0.003$ | $-87.79 \pm 0.10$ | $-110.94 \pm 0.10$ |
| RDMC | 32K | $12.35 \pm 0.11$ | $79.37 \pm 0.10$ | $0.29 \pm 0.02$ | $0.082 \pm 0.003$ | $-109.97 \pm 0.23$ | $-129.82 \pm 0.18$ |
| SLIPS | 32K | $4.07 \pm 0.40$ | $27.57 \pm 0.83$ | $\mathbf{0.18 \pm 0.01}$ | $0.073 \pm 0.003$ | $-87.88 \pm 0.10$ | $-110.88 \pm 0.06$ |
| DPSMC (DALD) | **1K** | $1.92 \pm 0.22$ | $29.05 \pm 1.51$ | $0.20 \pm 0.02$ | $0.062 \pm 0.003$ | $-83.77 \pm 0.07$ | $-108.45 \pm 0.05$ |
| DPSMC (DALD w/ LL) | **1K** | $1.57 \pm 0.33$ | $\mathbf{26.82 \pm 1.38}$ | $0.19 \pm 0.02$ | $0.046 \pm 0.004$ | $-85.22 \pm 0.11$ | $-109.34 \pm 0.08$ |
| DPSMC (OU) | **1K** | $\mathbf{1.14 \pm 0.24}$ | $27.27 \pm 1.06$ | $\mathbf{0.18 \pm 0.02}$ | $0.028 \pm 0.002$ | $\mathbf{-83.73 \pm 0.16}$ | $\mathbf{-108.23 \pm 0.07}$ |
| DPSMC (SI) | **1K** | $1.23 \pm 0.30$ | $28.78 \pm 1.78$ | $\mathbf{0.18 \pm 0.03}$ | $\mathbf{0.026 \pm 0.004}$ | $-87.54 \pm 0.11$ | $-111.06 \pm 0.08$ |

### Normalizing Constant & Sample Quality Ablations
Leveraging the unbiased marginal density estimates from Proposition 1, DPSMC was integrated into the RDSMC framework to perform partition function estimation ($\log Z_\pi$) alongside sample generation on Rings ($d=2$) and Funnel ($d=10$).

| Algorithm | Rings Radius TVD (↓) | Rings Angle TVD (↓) | Rings $\log Z_\pi$ Bias (↓) | Funnel KS Distance (↓) | Funnel $\log Z_\pi$ Bias (↓) |
|---|---|---|---|---|---|
| AIS | $\mathbf{0.10 \pm 0.00}$ | $0.15 \pm 0.00$ | $0.05 \pm 0.00$ | $0.07 \pm 0.00$ | $0.28 \pm 0.01$ |
| SMC | $\mathbf{0.10 \pm 0.00}$ | $0.15 \pm 0.00$ | $0.05 \pm 0.00$ | $0.07 \pm 0.00$ | $0.28 \pm 0.01$ |
| RDSMC | $0.13 \pm 0.01$ | $0.21 \pm 0.01$ | $0.03 \pm 0.00$ | $0.11 \pm 0.00$ | $0.28 \pm 0.10$ |
| DPSMC (OU) | $0.31 \pm 0.01$ | $\mathbf{0.14 \pm 0.01}$ | $\mathbf{0.02 \pm 0.01}$ | $\mathbf{0.06 \pm 0.00}$ | $\mathbf{0.12 \pm 0.07}$ |

### Key Findings
- On high-dimensional multimodal mixtures (GMM40, $d=50$), geometric annealing methods failed completely ($\epsilon\text{-}W_2 > 111$), while DPSMC family methods attained $\sim 26.82$, confirming the theoretical advantage of diffusion paths in traversing high-energy barriers.
- On the anisotropic Funnel target, incorporating the full-matrix control variate MMCVSI reduced the KS distance to $0.026$, outperforming isotropic score approximations by more than $60\%$.
- DPSMC achieved massive wall-clock speedups in parallel GPU settings by reducing sequential execution steps to $1\text{K}$, compared to $32\text{K}-131\text{K}$ for MCMC-based diffusion baselines.

## Highlights & Insights
- **Formulating Score Estimation as Auxiliary Posterior SMC Tracking**: Rather than restarting MCMC chains at every time step, DPSMC carries over auxiliary particles sequentially across time, providing a natural warm-start proposal distribution that speeds up inference.
- **Closed-Form Matrix Control Variates via Stein's Lemma**: Provides an analytical formula $\mathbf{A}_t^*$ minimizing score variance in expectation over the path marginals, and evaluates it on-the-fly without requiring additional gradient calls.
- **Action-Minimizing Optimal Schedule**: Grounded in the optimal control of measure curves, proving that the widely used empirical cosine schedule is the exact analytical minimizer of the Wasserstein velocity action functional.

## Limitations & Future Work
- **Dirac Contraction at Path Termination**: As $t \to 1$, the posterior $\varrho_{t,X}$ collapses towards a Dirac delta $\delta_X$, which leads to higher MALA rejection rates and particle degeneracy.
- **Variance Accumulation in Nested SMC**: When chained across long horizons within nested SMC schemes for partition function estimation, cumulative variance in product weights can still arise, motivating richer non-Gaussian stochastic interpolant paths.

## Related Work & Insights
- **vs RDMC (Huang et al., 2024) / SLIPS (Grenioux et al., 2024)**: These methods run independent unadjusted Langevin algorithms at each step to estimate scores, incurring strict sequential latency; DPSMC tracks auxiliary posteriors via SMC, slashing sequential evaluation rounds by up to two orders of magnitude.
- **vs RDSMC (Wu et al., 2025)**: RDSMC wraps samplers by running AIS at each step to estimate path marginals; DPSMC operates directly within the auxiliary particle system and yields strictly unbiased marginal density estimates by construction, offering a complementary drop-in enhancement.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a unified SMC framework for diffusion path score and density estimation with optimal matrix control variates.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous empirical validation across synthetic multimodal targets, anisotropic geometries, real-world Bayesian posteriors, and normalizing constant estimation.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, connecting Feynman-Kac path formulations to non-asymptotic KL divergence bounds.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly parallelizable, training-free paradigm for sampling from complex unnormalized densities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Contrastive Distribution Matching for Amortized Sequential Monte Carlo in Discrete Diffusion](https://en.papernotes.org/NeurIPS2026/optimization/contrastive_distribution_matching_for_amortized_sequential_monte_carlo_in_discre/)
- [\[NeurIPS 2026\] Differentiable Systematic Resampling for Variational Sequential Monte Carlo](https://en.papernotes.org/NeurIPS2026/optimization/differentiable_systematic_resampling_for_variational_sequential_monte_carlo/)
- [\[ICML 2026\] Efficient Stochastic Optimisation via Sequential Monte Carlo](../../ICML2026/optimization/efficient_stochastic_optimisation_via_sequential_monte_carlo.md)
- [\[NeurIPS 2026\] Provably Reliable Classifier Guidance via Cross-Entropy Control](https://en.papernotes.org/NeurIPS2026/optimization/provably_reliable_classifier_guidance_via_cross-entropy_control/)
- [\[NeurIPS 2026\] HyCO: A Hybrid Neural Solver for Combinatorial Optimization](https://en.papernotes.org/NeurIPS2026/optimization/hyco_a_hybrid_neural_solver_for_combinatorial_optimization/)

</div>

<!-- RELATED:END -->
