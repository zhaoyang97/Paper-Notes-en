---
title: >-
  [Paper Note] SplineFlow: Flow Matching for Dynamical Systems with B-Spline Interpolants
description: >-
  [NeurIPS 2026][Optimization][Continuous Normalizing Flows] SplineFlow constructs smooth, locally stable conditional probability paths via Cox-de Boor B-spline interpolation, eliminating the trajectory curvature distortion of linear flow matching while achieving over 100x speedup over adjoint-based Neural ODEs with provable derivative error bounds.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "Continuous Normalizing Flows"
  - "Flow Matching"
  - "Dynamical Systems"
  - "B-Spline Interpolation"
  - "Schrödinger Bridge"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/splineflow_flow_matching_for_dynamical_systems_with_b-spline_interpolants/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/splineflow_flow_matching_for_dynamical_systems_with_b-spline_interpolants/) for clean math rendering, diagrams, and cross-venue search.

# SplineFlow: Flow Matching for Dynamical Systems with B-Spline Interpolants

**Conference**: NeurIPS 2026  
**arXiv**: [2601.23072](https://arxiv.org/abs/2601.23072)  
**Code**: [https://github.com/santanurathod/SplineFlow](https://github.com/santanurathod/SplineFlow)  
**Area**: Optimization  
**Keywords**: Continuous Normalizing Flows, Flow Matching, Dynamical Systems, B-Spline Interpolation, Schrödinger Bridge  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/splineflow_flow_matching_for_dynamical_systems_with_b-spline_interpolants/](https://en.papernotes.org/NeurIPS2026/optimization/splineflow_flow_matching_for_dynamical_systems_with_b-spline_interpolants/)  

## TL;DR
SplineFlow constructs smooth, locally stable conditional probability paths via Cox-de Boor B-spline interpolation, eliminating the trajectory curvature distortion of linear flow matching while achieving over 100x speedup over adjoint-based Neural ODEs with provable derivative error bounds.

## Background & Motivation
Flow matching has emerged as a powerful, simulation-free framework for training continuous normalizing flows across generative modeling and physical dynamical systems. Unlike continuous normalizing flows parameterized by Neural ODEs, which demand computationally prohibitive numerical simulations and backpropagation via adjoint state methods, flow matching directly regresses a neural velocity field against tractable conditional paths. However, prevailing flow matching formulations are predominantly tailored for endpoint sample generation fidelity, almost universally adopting linear interpolants between pairs of observed states. In dynamical systems where physical variables evolve continuously over extended time horizons, these linear paths reduce the conditional velocity field to piecewise constant velocities with discontinuous derivatives at observation timestamps, failing to capture essential trajectory curvature and introducing substantial dynamic bias.

Constructing higher-degree conditional paths across multi-marginal observations without sacrificing stability or scalability is notoriously difficult. Naive global polynomial approaches, such as Lagrangian interpolation, suffer severely from Runge's phenomenon—uncontrolled wild oscillations near interval boundaries that corrupt velocity supervision. Global cubic splines achieve smooth second-order derivatives, but their non-local dependency structure renders them hypersensitive to boundary conditions and limits local path control. Meanwhile, Hermite interpolation requires exact derivative observations at every sampling site, information that is rarely available in empirical dynamical datasets. Furthermore, under sparse or irregular sampling regimes where substantial portions of temporal observations are missing, linear paths degrade catastrophically as straight-line connections drift further away from non-linear physical manifolds.

This paper tackles these limitations by leveraging B-splines—piecewise polynomial functions defined recursively with compact local support—to construct conditional probability paths for continuous normalizing flows. **Core idea: construct smooth, degree-controlled conditional probability paths using B-splines via the Cox-de Boor recursion formula, deriving closed-form conditional velocity fields with provable first-derivative approximation bounds for deterministic ODEs, and pairing them with simulation-free Schrödinger Bridges to model stochastic SDE dynamics.**

## Method

### Overall Architecture
SplineFlow processes discrete, potentially irregularly sampled trajectories $\{X_i\}_{i=0}^{N-1}$ to learn the continuous-time dynamics of underlying deterministic or stochastic systems. For an ODE system, it trains a time-dependent neural velocity field $u_\theta(t, x)$; for an SDE system driven by Brownian noise, it jointly trains a probability flow velocity network $u_\theta(t, x)$ and a score network $s_\phi(t, x)$ using the simulation-free Schrödinger Bridge (SF2M) formulation. The overarching pipeline consists of three sequential phases: first, fitting a degree-$m$ B-spline mean interpolant $\mu(t)$ to discrete temporal observations; second, analytically evaluating the exact time derivative $\mu'(t)$ to establish closed-form conditional velocity targets (along with diffusion-compensating variance derivatives in stochastic regimes); and third, training the neural networks via weighted mean squared error regression, followed by forward numerical integration at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Trajectory Observations<br/>X = [x(t0), x(t1), ..., x(tn)]"] --> B["B-Spline Conditional Path Construction<br/>Cox-de Boor recursion with local compact support"]
    B --> C["Analytical Velocity Field Derivation<br/>Closed-form derivative evaluation for target ut(x|z)"]
    C --> D{"System Dynamics Formulation"}
    D -->|Deterministic ODE| E["Deterministic Flow Matching Regression<br/>Minimizing MSE between neural velocity and spline derivative"]
    D -->|Stochastic SDE| F["Stochastic Extension via SF2M Regression<br/>Joint drift velocity and score network optimization"]
    E --> G["Continuous Dynamic Trajectory Sampling<br/>Forward ODE / Euler-Maruyama SDE integration"]
    F --> G
```

### Key Designs

**1. B-Spline Conditional Path Construction: Local Stability Without Polynomial Oscillation**

To resolve the curvature loss of linear interpolation and the boundary instability of global polynomials, SplineFlow models the conditional path mean $\mu(t)$ as a linear combination of degree-$m$ B-spline basis functions. Given an observation sequence $X = [x_{t_0}, x_{t_1}, \dots, x_{t_n}] \in \mathbb{R}^{(n+1) \times d}$, the basis functions $\mathcal{B}_{j,m}(t)$ are generated recursively using the Cox-de Boor formula:
$$
\mathcal{B}_{j,m}(t) = \frac{t - t_j}{t_{j+m} - t_j} \mathcal{B}_{j,m-1}(t) + \frac{t_{j+m+1} - t}{t_{j+m+1} - t_{j+1}} \mathcal{B}_{j+1,m-1}(t), \quad \forall m \ge 1
$$
where degree-0 bases act as indicator functions $\mathcal{B}_{j,0}(t) = \mathbf{1}_{[t_j, t_{j+1})}(t)$. The interpolant $\mu(t) = \sum_{j=0}^n c_{j,m} \mathcal{B}_{j,m}(t)$ satisfies the exact interpolation constraints $\mu(t_j) = x_{t_j}$ for all $j \in \{0, \dots, n\}$. Because B-spline bases possess compact local support—each basis is non-zero only across $m+1$ adjacent knot intervals—perturbing or omitting an observation point only affects the local neighborhood, completely avoiding Runge's phenomenon. The paper formally proves that linear interpolation is precisely the degree-$m=1$ special case of B-spline interpolation, and shows that for functions with bounded $m$-th derivatives, B-splines achieve a function approximation error of $\mathcal{O}(n^{-m})$ compared to $\mathcal{O}(n^{-2})$ for linear interpolants.

**2. Analytical Velocity Field Derivation: Exact Continuity and Asymptotic Error Bounds**

Having established the mean interpolant $\mu(t)$, SplineFlow constructs the conditional probability path as a Gaussian envelope $p_t(x|z) = \mathcal{N}(x; \mu_t(z), \sigma^2 I)$ where $\sigma \to 0$. The authors prove that the induced marginal distribution $p_t(x) = \int p_t(x|z) q(z) dz$ precisely recovers the observational marginal distributions $p_{t=t_j}(x) = q(x_{t_j})$ and rigorously satisfies the continuity equation $\frac{\partial p_t}{\partial t} + \nabla \cdot (u_t p_t) = 0$. Because $\sigma$ is constant, the conditional velocity field that induces this path simplifies exactly to the time derivative of the spline mean: $u_t(x|z) = \mu_t'(z)$. Utilizing classical divided difference relations, SplineFlow computes this velocity in closed analytical form:
$$
u_t(x|z) = \sum_{j=1}^n m \cdot c_{j,m} \left( \frac{\mathcal{B}_{j,m-1}(t)}{t_{j+m} - t_j} - \frac{\mathcal{B}_{j+1,m-1}(t)}{t_{j+m+1} - t_{j+1}} \right)
$$
This explicit form leads directly to Theorem 4.1: the error between the trained neural velocity field $u_\theta(t, x)$ and the true physical dynamics $f'(t)$ decomposes into the empirical regression loss plus the spline derivative approximation error:
$$
\mathbb{E}_{t,x}[\|u_\theta(t, x) - f'(t)\|] \le \sqrt{\text{Training Loss}} + \mathcal{O}(n^{-m+1})
$$
Whereas linear interpolants are fundamentally bottlenecked by an $\mathcal{O}(n^{-1})$ derivative error, selecting $m \ge 2$ significantly drives down the intrinsic approximation error component, ensuring that the regressed field faithfully captures underlying physical velocity.

**3. Deterministic Flow Matching Regression: Simulation-Free Velocity Learning**

For systems governed by ordinary differential equations, SplineFlow optimizes the neural velocity field $u_\theta$ without requiring numerical ODE integration during training. Training proceeds by sampling random query times $t \sim \mathcal{U}(t_0, t_n)$ and evaluation states $x_t \sim p_t(x|z)$ for minibatches of trajectories, directly minimizing the mean squared regression error:
$$
\mathcal{L}_{\mathrm{ODE}}(\theta) = \frac{1}{|\mathcal{B}|} \sum_{X \in \mathcal{B}} \| u_\theta(t, x_t) - u_t(x_t|z) \|_2^2
$$
The calculation of B-spline coefficients and derivative queries is performed as a fast, one-time preprocessing step with an overall computational complexity of $\mathcal{O}(N D m (n m + Q))$, requiring merely a few seconds even for 14-dimensional systems. Once trained, trajectory generation from any unseen initial state $x_0$ involves standard forward numerical integration via adaptive Runge-Kutta solvers (e.g., dopri5), bypassing the costly backward adjoint passes that hinder Neural ODE scalability.

**4. Stochastic Extension via SF2M Regression: Spline-Bridges for SDE Dynamics**

To model stochastic dynamical systems governed by Itô SDEs $dx_t = u_t(x_t) dt + \sigma dw_t$, SplineFlow extends the simulation-free Schrödinger Bridge (SF2M) framework by creating a Spline-Bridge conditional Gaussian path $p_t(x|z) = \mathcal{N}(x; \mu_t(z), \sigma_t^2(z) I)$. Because the SDE drift can be decomposed into the probability flow velocity and the score function via $u_t(x) = u_t^o(x) + \frac{\sigma^2}{2} \nabla_x \log p_t(x)$, SplineFlow simultaneously trains $u_\theta(t, x)$ and $s_\phi(t, x)$ with time-conditional weighting $\lambda(t) = \sigma_t(z)$:
$$
\mathcal{L}_{\mathrm{SplineFlow}}(\theta, \phi) = \mathbb{E} \left[ \| u_\theta(t, x) - (\epsilon \sigma_t'(z) + \mu_t'(z)) \|^2 + \| \lambda(t) s_\phi(t, x) + \epsilon \|^2 \right]
$$
where $\epsilon \sim \mathcal{N}(0, I)$. Two variance schedules are formulated: a constant variance scheme $\sigma_t(z) = \sigma$ (yielding $\sigma_t' = 0$, preferred for standard physical SDEs) and a piecewise quadratic scheme $\sigma_t^2(z) = \frac{\sigma^2}{(t_{j+1} - t_j)^2}(t - t_j)(t_{j+1} - t)$ (which shrinks variance to zero at all observation points, optimized for unpaired cellular trajectory modeling). At inference time, the constant diffusion $\sigma$ is estimated from trajectory quadratic variations, and trajectories are integrated via the Euler-Maruyama scheme.

### Loss & Training
The neural architectures across all experiments employ 4-layer MLPs with hidden widths of 256 for lower-dimensional ODEs/SDEs, 2048 for the chaotic Lorenz and HopperPhysics benchmarks, and 64 for cellular transcriptomics. Models are optimized using AdamW with an initial learning rate of $5 \times 10^{-4}$ under a Cosine Annealing schedule over 10,000 epochs. The optimal spline degree $m$ is selected via leave-one-out cross-validation on the training set, exhibiting a strong Spearman rank correlation of $\rho = 0.85$ with ground-truth test performance.

## Key Experimental Results

### Main Results
The authors evaluated SplineFlow on six deterministic benchmark ODE dynamical systems: Exponential Decay, Harmonic Oscillator, Damped Harmonic Oscillator, Lotka–Volterra predator-prey dynamics, MuJoCo HopperPhysics, and the chaotic Lorenz system under regular sampling ($p=0$) and varying irregular sampling missingness rates $p \in \{0.25, 0.5, 0.75\}$.

| System ($p=0$) | Metric | SplineFlow | TFM (Linear FM) | LatentODE (Adjoint) | Relative Gain vs. TFM |
|----------------|--------|------------|-----------------|---------------------|-----------------------|
| Exp-Decay | MSE | **8.90e-5** | 6.60e-4 | 1.00e-4 | 86.5% error reduction |
| Harmonic | MSE | **3.70e-4** | 1.81e-1 | 8.20e-4 | ~3 orders of magnitude gain |
| Damped Harmonic | MSE | **9.50e-5** | 1.50e-2 | 1.20e-4 | 99.4% error reduction |
| Lotka–Volterra | MSE | 8.60e-2 | 1.84e-1 | **1.56e-3** | 2.1x lower MSE |
| HopperPhysics | MSE | **1.41** | 1.55 | 1.89 | Preserves linear optimality |
| Lorenz | MSE | **6.39e-1** | 2.44 | 1.16 | Outperforms all baselines |

In terms of training runtime, LatentODE required $2.80\text{e}4$ to $1.21\text{e}5$ seconds across these benchmarks due to costly forward-backward ODE simulations, whereas SplineFlow required only $190$ to $279$ seconds—delivering an empirical **speedup of $147\times$ to $597\times$**.

For stochastic SDE dynamics under regular sampling ($p=0$, evaluated over 5 random seeds):

| Dataset ($p=0$) | Model | MSE (SDE) | Wasserstein $\mathcal{W}_2$ | MMD | Energy Distance |
|-----------------|-------|-----------|----------------------------|-----|-----------------|
| Lotka–Volterra | SF2M (Linear Bridge) | $0.460 \pm 0.097$ | $0.443 \pm 0.050$ | $0.125 \pm 0.024$ | $0.465 \pm 0.094$ |
| Lotka–Volterra | **SplineFlow ($m=2$)** | **$0.273 \pm 0.014$** | **$0.294 \pm 0.003$** | **$0.042 \pm 0.003$** | **$0.156 \pm 0.013$** |
| Lorenz System | SF2M (Linear Bridge) | $2.159 \pm 0.008$ | $0.632 \pm 0.008$ | $0.130 \pm 0.003$ | $0.404 \pm 0.011$ |
| Lorenz System | **SplineFlow ($m=4$)** | **$1.227 \pm 0.056$** | **$0.180 \pm 0.015$** | **$0.005 \pm 0.002$** | **$0.037 \pm 0.008$** |

### Ablation Study
The effects of spline degree $m \in \{1, 2, 3, 4, 5\}$ across different observation missingness probabilities $p$ were ablated on the Damped Harmonic Oscillator and HopperPhysics systems:

| System & Configuration | $p=0$ (Full) MSE | $p=0.5$ (50% Missing) MSE | $p=0.75$ (75% Missing) MSE | Observed Phenomenon |
|------------------------|------------------|---------------------------|----------------------------|---------------------|
| Damped Harmonic $m=1$ (Linear) | 1.97e-2 | 3.19e-2 | 1.71e-1 | High curvature distortion |
| Damped Harmonic $m=2$ (Quadratic) | 6.50e-5 | 5.40e-5 | 4.15e-4 | Captures oscillatory path |
| Damped Harmonic $m=4$ (Quartic) | 7.20e-5 | **4.70e-5** | **3.40e-5** | Best accuracy under extreme sparsity |
| Damped Harmonic $m=5$ (Quintic) | 9.50e-5 | 4.70e-5 | 4.80e-5 | Gains saturate beyond $m=4$ |
| HopperPhysics $m=1$ (Linear) | **1.41** | **1.83** | **3.34** | Optimal for linear mechanics |
| HopperPhysics $m=3$ (Cubic) | 12.5 | 6.38e4 | 1.73e4 | Overfitting on linear dynamics |

### Key Findings
- **High-degree splines shine in non-linear, sparse regimes**: For systems with oscillatory or non-linear behaviors (Damped Harmonic, Lotka–Volterra), the advantage of SplineFlow over linear flow matching widens dramatically as observation sparsity increases; at $p=0.75$, quartic B-splines achieve an MSE of $3.4 \times 10^{-5}$ compared to $1.7 \times 10^{-1}$ for linear interpolants.
- **Match spline degree to intrinsic complexity**: When the ground-truth dynamics are approximately linear in time (e.g., MuJoCo HopperPhysics), $m=1$ B-splines perform best, confirming the theoretical identity that linear interpolation is a degree-1 B-spline. Forcing $m \ge 3$ on linear dynamics introduces unnecessary local curvature fluctuations that degrade test performance.
- **Superior trajectory inference in biological manifolds**: On Axolotl brain regeneration Stereo-seq spatial transcriptomics and Embryoid developmental datasets with PHATE embeddings, SplineFlow with $m=5$ cuts MMD and Energy distances by over 38% compared to SF2M and MOTFM during temporal interpolation.

## Highlights & Insights
- **Theoretically grounded unification of B-splines and flow matching**: Rather than an ad-hoc heuristic, the framework formally proves the satisfaction of the continuity equation, observational marginal recovery, and a rigorous error decomposition bounding neural velocity generalization by B-spline derivative rates.
- **Simulation-free speed with adjoint-level fidelity**: Overcomes the longstanding dilemma between simulation-heavy Neural ODE accuracy and simulation-free flow matching fidelity, yielding comparable or superior precision to adjoint methods while training over 100x faster.
- **Seamless handling of non-uniform and irregular time grids**: The recursive Cox-de Boor evaluation naturally accepts arbitrary knot vectors, enabling robust dynamic modeling on irregularly sampled observational time series without requiring synthetic uniform re-gridding.

## Limitations & Future Work
- **Static knot placement**: Knot sequences are currently anchored directly to observational timestamps; learning data-adaptive knot placement during training could further optimize representation efficiency in high-gradient regimes.
- **Restriction to additive constant diffusion**: The current stochastic formulation assumes an additive scalar diffusion coefficient $g(t) = \sigma$, leaving state-dependent or anisotropic diffusion matrices as an open direction for future work.

## Related Work & Insights
- **vs. Trajectory Flow Matching (TFM) [Zhang et al., 2024]**: TFM extended flow matching to multi-marginal trajectories but remained restricted to piecewise linear paths; SplineFlow generalizes this to arbitrary-degree B-splines, removing derivative discontinuities.
- **vs. Multi-Marginal Flow Matching (MMFM) [Rohbeck et al., 2025]**: MMFM introduced cubic splines driven by minimum curvature heuristics, but lacks degree flexibility, causing severe degradation on approximately linear systems like HopperPhysics where SplineFlow easily adapts via $m=1$.
- **vs. NeuralODE / LatentODE [Chen et al., 2018a; Rubanova et al., 2019]**: Adjoint sensitivity methods require expensive forward-backward ODE solves at every iteration; SplineFlow replaces simulation with closed-form regression, running 147–597x faster with identical or superior MSE.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking formulation of B-spline probability paths for flow matching with comprehensive derivative convergence proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 6 ODE/SDE dynamical systems, irregular sampling regimes, real single-cell spatial transcriptomics, and complete ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous mathematical derivations and well-structured empirical demonstrations.
- Value: ⭐⭐⭐⭐⭐ Significant breakthrough for simulation-free scientific machine learning and biological trajectory inference.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Compatible Likelihoods for Flow Matching on Manifolds](https://en.papernotes.org/NeurIPS2026/optimization/compatible_likelihoods_for_flow_matching_on_manifolds/)
- [\[NeurIPS 2026\] Path-Guided Flow Matching for Dataset Distillation](https://en.papernotes.org/NeurIPS2026/optimization/path-guided_flow_matching_for_dataset_distillation/)
- [\[NeurIPS 2026\] Universal Approximation Theorems for Dynamical Systems with Infinite-Time Horizon Guarantees](https://en.papernotes.org/NeurIPS2026/optimization/universal_approximation_theorems_for_dynamical_systems_with_infinite-time_horizo/)
- [\[NeurIPS 2026\] A Minimal Interpretable Architecture for Zero-Shot Reconstruction of Dynamical Systems](https://en.papernotes.org/NeurIPS2026/optimization/a_minimal_interpretable_architecture_for_zero-shot_reconstruction_of_dynamical_s/)
- [\[NeurIPS 2026\] Learning Provable Neural Network Observer for Uncertain Dynamical Systems](https://en.papernotes.org/NeurIPS2026/optimization/learning_provable_neural_network_observer_for_uncertain_dynamical_systems/)

</div>

<!-- RELATED:END -->
