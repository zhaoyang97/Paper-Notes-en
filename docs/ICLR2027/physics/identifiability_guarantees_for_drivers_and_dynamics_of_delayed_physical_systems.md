---
title: >-
  [Paper Note] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems
description: >-
  [ICLR 2027][Physics & Scientific Computing][Stochastic Delay Differential Equations] L0-NDDE proves population and finite-sample identifiability of instantaneous and lagged drivers and drift for ergodic chaotic SDDEs via L0 input gating, achieving top average ranks on CausalDynamics and Dysts.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Stochastic Delay Differential Equations
  - Identifiability
  - L0 Regularization
date: 2026-12-19
content_hash: 6095bb5a26639476
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/) for clean math rendering, diagrams, and cross-venue search.

# Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems

**Conference**: ICLR 2027  
**arXiv**: [2609.37944](https://arxiv.org/abs/2609.37944)  
**OpenReview**: [https://openreview.net/forum?id=ky1FGkigql](https://openreview.net/forum?id=ky1FGkigql)  
**Code**: [https://anonymous.4open.science/r/ODEDriverIdentifiability-C325/README.md](https://anonymous.4open.science/r/ODEDriverIdentifiability-C325/README.md)  
**Area**: Physics & Scientific Computing  
**Keywords**: Stochastic Delay Differential Equations, Identifiability, $L_0$ Regularization, Neural Differential Equations, Chaotic Dynamical Systems  
**Web**: [https://en.papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/](https://en.papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/)  

## TL;DR
This paper introduces $L_0$-NDDE, a neural delay differential equation with relaxed $L_0$ input gating, and establishes the first population and finite-sample identifiability guarantees for both instantaneous and lagged structural drivers and drift of ergodic chaotic stochastic delay differential equations (SDDEs), outperforming competing causal discovery and feature-selection methods on CausalDynamics and 40 chaotic systems from Dysts.

## Background & Motivation
Many natural physical systems—including climate oscillations such as ENSO, ecological dynamics, and neural populations—evolve based not only on their present state but also on time-delayed feedback from past states. Formally, these non-Markovian systems are governed by stochastic delay differential equations (SDDEs) rather than Markovian stochastic differential equations (SDEs), and their lagged couplings commonly induce oscillations, ergodicity (long-term statistics independent of initial conditions), and chaos (exponential divergence of nearby trajectories). Existing scientific machine learning has largely focused on Markovian SDEs: Neural ODEs (NODEs) and their delayed extensions can fit local derivatives from observations yet often fail to preserve long-term invariant distributions over extended rollouts, while physics-informed neural networks (PINNs) and symbolic regression require known parametric forms or precomputed operator libraries and incur high computational cost.

Recovering interpretable physical drivers alongside physically consistent long-horizon dynamics requires identifiability—unique recoverability of the true drivers and drift from data. Time-series causal discovery methods such as PCMCI+, DYNOTEARS, VARLiNGAM, NGC, and CUTS+ operate in discrete time and typically rely on strong assumptions like acyclicity or the absence of instantaneous links, which continuous-time physical systems routinely violate. An alternative line embeds sparse feature selection into Neural ODEs (such as adaptive group lasso AGL or $L_1$-penalized C-NODE), yet prior identifiability proofs hold only for Markovian SDEs, and applying norm penalties to network weights impairs approximation accuracy on complex nonlinear drifts, severely degrading long-term chaotic statistics.

This paper's angle is to switch input features on and off via an $L_0$ penalty without penalizing neural network weights—avoiding AGL's reliance on an initial consistent estimator, lifting ergodicity and mixing analysis to the infinite-dimensional segment space of SDDEs, and allowing the drift network to fit selected drivers cleanly. **Core idea: develop $L_0$-NDDE combining Hard-Concrete relaxed $L_0$ input gating, gradient standardization, and post-training exterior linear confinement, backed by theoretical guarantees for SDDE strong-solution well-posedness, population and finite-sample $L_0$ exact support recovery, and ergodicity of the learned system.**

## Method

### Overall Architecture
The paper models a $D$-dimensional continuous-time SDDE with $q$ known ordered delays $0 < \tau_1 < \dots < \tau_q$ (and maximum delay $\tau_{\max}=\tau_q$):

$$
dX_t = G(X_t, X_{t-\tau_1}, \dots, X_{t-\tau_q})\,dt + \Sigma\,dW_t,\quad G_j(x_0,\dots,x_q) = f_j(m_j^0 \odot x_0, \dots, m_j^q \odot x_q)
$$

where $M \in \{0,1\}^{D \times D \times (q+1)}$ is a sparse binary tensor encoding instantaneous ($a=0$) and lagged ($a=1,\dots,q$) structural drivers, $f_j$ is the nonlinear drift for coordinate $j$, and $\Sigma$ is an invertible diffusion matrix. Starting from discrete observations of a single trajectory, the pipeline constructs the lagged state and standardizes each coordinate by its estimated gradient mean and standard deviation; a relaxed $L_0$ input gate then selects active instantaneous and lagged drivers fed into lightweight $\tanh$-MLP drift networks trained with an Euler integrator, $L_0$ sparsity penalty, and gradient penalty; finally, at inference time, a linear restoring force is applied outside a data-enclosing hypercube so the bounded neural drift satisfies dissipativity and geometric ergodicity during long-horizon rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed Trajectory X_t<br/>Build Lagged State Z_t"] --> B["Gradient Standardization &<br/>Relaxed L0 Input Gating"]
    B --> C["Delayed Drift MLPs<br/>Euler Increment Prediction"]
    C --> D["Population & Finite-Sample<br/>L0 Identifiability Theory"]
    D -->|Converge & Fix Binary Mask| E["Inference-Time Exterior<br/>Linear Confinement"]
    E --> F["Identifiable Driver Mask M<br/>& Stable Long-Horizon Rollouts"]
```

### Key Designs

**1. Gradient Standardization & Relaxed $L_0$ Input Gating: Select features without harming drift approximation**

In chaotic dynamical reconstruction, applying norm regularization directly to neural network weights—as in AGL, C-NODE, and PathReg—restricts network capacity, raises training error, and distorts long-term attractor statistics. Moreover, when state coordinates evolve at vastly different rates, smooth dimensions with near-zero gradients can be trivially approximated by their mean, causing the model to mask out all their true drivers. $L_0$-NDDE first standardizes each dimension by the mean and standard deviation of its estimated gradient so smooth dimensions retain meaningful supervision, then relaxes the binary mask $M$ using the Hard-Concrete distribution of Louizos et al. (2018) with a sharp temperature $\beta=0.33$ stretched over $[-0.1, 1.1]$ and clamped to $[0,1]$, pushing most samples to exact 0 or 1 before thresholding logits at 0.5 at inference.

This decouples structural sparsity from nonlinear drift approximation: the $L_0$ penalty acts solely on gate logits without imposing weight decay on the $\tanh$-MLPs, allowing the networks to accurately fit the drift once irrelevant inputs are turned off. Adding a gradient penalty further enforces Lipschitz regularity consistent with the theoretical assumptions and curbs overfitting to spurious correlations in structure discovery.

**2. Population & Finite-Sample $L_0$ Identifiability Theory for SDDEs: Guarantee exact support recovery under permissive physical assumptions**

Existing identifiability guarantees for neural graphical models apply only to Markovian SDEs and break down when dynamics depend on historical path segments. By lifting the SDDE to the segment process $X_t^{\mathrm{seg}}$ on the infinite-dimensional space $\mathcal{C} = C([-\tau_{\max}, 0]; \mathbb{R}^D)$, the authors first prove existence of a unique non-exploding strong solution via the method of steps under permissive assumptions (local Lipschitzness, a radial Khasminskii non-explosion bound, invertible non-degenerate noise, and finite energy), and establish via a Cameron–Martin control argument that the joint occupation measure $\bar{\mu}_T^q$ has full support on $\mathbb{R}^{D(q+1)}$. At the population level, whenever every true edge has positive signal strength $s_{\min} = \min_{M_{ij}^a=1}\|G_j - \Pi_{-(i,a)} G_j\|_{L^2(\bar{\mu}_T^q)} > 0$ and the penalty satisfies $0 < \lambda < (T-\tau_{\max})s_{\min}^2 / d_{\max}$, minimizing the $L_0$-penalized risk

$$
J_\lambda(\widetilde{G}, \tilde{M}) = \mathcal{R}_T(\widetilde{G}) + \lambda \sum_{a=0}^q \|\tilde{M}^a\|_0
$$

uniquely recovers both $\tilde{M}=M$ and $\widetilde{G}=G$ everywhere without requiring a priori knowledge of the sparsity level or an initial consistent estimator as needed by AGL.

To extend recovery to discrete finite samples from a single trajectory, the paper introduces delay-adapted dissipativity (Assumption 6): far from the center, instantaneous restoring damping $\beta_0$ strictly dominates the summed destabilizing rates of all lagged terms ($B = \sum_{a=1}^q(\beta_a+\varepsilon_a) < \beta_0$), while arbitrary chaotic dynamics remain permitted inside a compact ball. Under this condition, the segment process admits a unique invariant measure with geometric convergence in total variation (Theorem 3), yielding exponential $\beta$-mixing and a uniform empirical-process deviation bound $\varepsilon_n(\delta;\rho,\epsilon)$ over locally finite-covering model classes. Whenever $\varepsilon_n(\delta;\rho,\epsilon)$ falls below the objective margin $\gamma(\lambda) = \min\{\lambda, T_\circ s_{\min}^2 - \lambda d_{\max}\}$, every global minimizer of the Euler empirical $L_0$ objective achieves exact support recovery and controlled $L^2(\mu_\infty^q)$ drift error with probability at least $1-\delta$ (Theorem 4).

**3. Inference-Time Exterior Linear Confinement: Bridge bounded neural networks and unbounded dissipativity**

Finite-sample identifiability and ergodicity require an unbounded restoring drift at infinity (Assumption 6), whereas $\tanh$-MLPs without skip connections are globally bounded by construction and can drift away during long autoregressive rollouts if a trajectory exits the training support. To satisfy dissipativity without constraining training-time expressivity, the authors apply a post-hoc exterior linear confinement to the learned drift:

$$
\widetilde{G}_{\theta, R}(z) = \widetilde{f}_\theta(z) - K \cdot \bigl(u - \Pi_{R, c}(u)\bigr),\quad u = x_0 - c
$$

where $\Pi_{R, c}$ projects onto the hypercube centered at $c$ with radius $R$, and $K=\mathrm{diag}(\kappa_1,\dots,\kappa_D)$ is a positive diagonal damping matrix. Choosing $R$ large enough to enclose all training observations (with $c=0$) leaves the fitted dynamics completely untouched inside the data box while exerting an inward linear restoring pull outside, guaranteeing non-explosion, a unique invariant measure, and geometric ergodicity by construction (Proposition 2), alongside a total-variation error bound between the true and learned stationary laws (Proposition 3).

### Loss & Training
Under regular discrete sampling, the empirical objective combines Euler one-step increment MSE, relaxed $L_0$ sparsity penalty, and gradient penalty, averaging 3 Hard-Concrete mask samples per batch using Adam (learning rate $10^{-3}$, batch size 128). Each coordinate drift $f_j$ is parameterized by a 2-layer MLP with 8 hidden units per layer and $\tanh$ activations. Training starts with an unpenalized warm-up phase (100 iterations on CausalDynamics; tuned to 0 on Dysts), followed by penalized optimization with 200-iteration early-stopping patience. On Dysts, once sparsification converges, the binary mask $\tilde{M}$ is frozen and the drift MLPs are fine-tuned for `n_iter_after_convergence` additional iterations (200 for $L_0$-NDDE) to minimize drift error. Because all benchmark systems are low-dimensional and architectures are compact, all experiments run on CPUs.

## Key Experimental Results

### Main Results
On the **CausalDynamics benchmark** (14,000+ simulated dynamical systems spanning 3D Simple chaotic systems, 3–10D Coupled MLP systems, and two Climate models MAOOAM and ENSO; sparsity hyperparameters tuned solely on Simple Lorenz84 and transferred across all tasks), $L_0$-NDDE achieves the best average rank across all three metrics (Table 1):

| Method | Simple Default (SHD / AUROC / AUPRC) | Coupled Default (SHD / AUROC / AUPRC) | Coupled Time-lag (SHD / AUROC / AUPRC) | Climate MAOOAM (SHD / AUROC / AUPRC) | Climate ENSO (SHD / AUROC / AUPRC) | Avg. Rank (SHD / AUROC / AUPRC) |
|--------|--------------------------------------|---------------------------------------|----------------------------------------|--------------------------------------|------------------------------------|---------------------------------|
| PCMCI+ | 41.04 / .52 / .71 | 224.80 / .67 / .25 | 327.72 / .58 / .24 | 80.00 / .69 / .88 | 529.36 / .57 / .70 | 7.30 / 4.10 / 5.25 |
| F-PCMCI | 35.30 / .51 / .70 | 192.90 / .67 / .27 | 350.61 / .59 / .24 | 130.00 / .50 / .81 | 530.27 / .57 / .70 | 5.80 / 4.80 / 6.05 |
| NGC | 28.91 / .50 / .69 | 840.95 / .50 / .15 | 793.67 / .50 / .20 | 31.00 / .50 / .81 | 337.09 / .50 / .67 | 7.90 / 9.85 / 10.90 |
| AGL | 26.60 / .52 / .71 | 319.04 / .53 / .33 | 315.54 / .52 / .35 | 30.00 / .56 / .86 | 337.09 / .54 / .69 | 5.55 / 5.80 / 4.35 |
| C-NODE ($L_1$) | 24.07 / .64 / .79 | 253.91 / .64 / .43 | 273.57 / .59 / .43 | 42.00 / .88 / .97 | 335.36 / .49 / .66 | 4.50 / 3.45 / 3.35 |
| **$L_0$-NDDE (Ours)** | **26.42 / .64 / .80** | **205.35 / .64 / .43** | **222.34 / .60 / .43** | **40.00 / .86 / .96** | **325.54 / .58 / .75** | **2.50 / 1.75 / 2.10** |

On the **Dysts chaotic dynamics benchmark** (40 low-dimensional chaotic systems with accessible Jacobians: 5 for hyperparameter selection, 35 for testing; trained on one noisy 50-Lyapunov-time trajectory and evaluated on three 250-Lyapunov-time rollouts), reporting median values and average fractional ranks (Table 2):

| Method | NRMSE ↓ (Med. / Rank) | VLPT ↑ (Med. / Rank) | FLEE ↓ (Med. / Rank) | $D_{KY}$ ↓ (Med. / Rank) | LSD ↓ (Med. / Rank) | $D_{stsp}$ ↓ (Med. / Rank) | SHD ↓ (Med. / Rank) |
|--------|-----------------------|----------------------|----------------------|--------------------------|---------------------|----------------------------|---------------------|
| AGL | 1.15 / 2.69 | 2.85 / 3.14 | 0.25 / 3.47 | 0.88 / 3.82 | 14.71 / 2.82 | 3e6 / 4.37 | 0.44 / 4.46 |
| PathReg | 1.19 / 2.49 | 4.33 / 3.24 | 0.25 / 3.78 | 0.89 / 3.90 | 16.99 / 3.02 | 3e6 / 4.62 | 0.22 / 2.70 |
| C-NODE | 1.53 / 4.05 | 4.61 / 3.39 | 0.20 / 3.00 | 0.72 / 3.17 | 37.79 / 4.08 | 34.60 / 2.86 | 0.17 / 2.67 |
| NODE | 1.20 / 2.94 | 5.12 / 2.63 | 0.16 / 2.51 | 0.076 / 2.17 | 13.99 / 2.57 | 4.29 / 1.62 | 0.22 / 2.70 |
| **$L_0$-NDDE (Ours)** | **1.19 / 2.83** | **6.54 / 2.60** | **0.16 / 2.25** | **0.075 / 1.94** | **14.75 / 2.50** | **2.50 / 1.54** | **0.11 / 2.45** |

### Ablation Study
Appendix D.5 ablates the gradient penalty on the CausalDynamics benchmark (Table 5):

| Config | Simple Confounder (SHD / AUROC / AUPRC) | Coupled Default (SHD / AUROC / AUPRC) | Coupled Time-lag (SHD / AUROC / AUPRC) | Climate MAOOAM (SHD / AUROC / AUPRC) | Climate ENSO (SHD / AUROC / AUPRC) | Note |
|--------|-----------------------------------------|---------------------------------------|----------------------------------------|--------------------------------------|------------------------------------|------|
| Full model ($L_0$-NDDE) | 16.25 / .58 / .66 | 205.35 / .64 / .43 | 222.34 / .60 / .43 | 40.00 / .86 / .96 | 325.54 / .58 / .75 | full model (gradient penalty coeff. 100) |
| w/o Gradient Penalty | 18.21 / .58 / .65 | 215.08 / .63 / .42 | 233.58 / .59 / .41 | 49.00 / .85 / .96 | 341.27 / .52 / .68 | higher SHD on 9/10 subsets; ENSO AUROC drops by 0.06 |

### Key Findings
- **Decoupling feature selection from weight regularization drives long-term physical consistency**: Kendall-$\tau$ rank-correlation tests (Figure 3) show statistically significant associations between both SHD and training MSE and the key reconstruction metrics ($D_{KY}$, $D_{stsp}$, and VLPT). AGL, PathReg, and C-NODE penalize network weights, raising training error and causing severe long-term distributional collapse (median $D_{stsp}$ of $3\times 10^6$ for AGL and PathReg); unregularized NODE fits training trajectories well but cannot recover sparse drivers (SHD 0.22). By gating inputs without shrinking weights, $L_0$-NDDE achieves the lowest SHD (0.11) alongside top ranks across six metrics (VLPT 6.54, $D_{KY}$ 0.075, $D_{stsp}$ 2.50).
- **Gradient penalty curbs spurious edges in causal discovery**: On CausalDynamics, adding gradient penalty lowers SHD on 9 of 10 subsets (only Coupled Noise is slightly higher: 144.20 vs. 142.67) and notably improves ENSO (SHD 325.54 vs. 341.27, AUROC 0.58 vs. 0.52). On Dysts, however, hyperparameter search selects a gradient penalty of 0 for $L_0$-NDDE, suggesting slope regularization is less helpful when prioritizing long-horizon trajectory fidelity.
- **Single-system hyperparameter transfer induces density bias**: Tuning $\lambda$ solely on 3D Lorenz84 yields overly dense graphs on higher-dimensional Coupled systems in CausalDynamics, where pruning-based methods like RCD and GRaSP occasionally attain lower SHD, even though $L_0$-NDDE maintains superior edge ranking (AUROC/AUPRC).

## Highlights & Insights
- **End-to-end theoretical chain for non-Markovian SDDEs**: Connecting method-of-steps well-posedness, Cameron–Martin full support, population $L_0$ support recovery, delay-adapted geometric ergodicity, and exponential $\beta$-mixing into a finite-sample recovery theorem provides a rigorous theoretical blueprint for learning delayed physical systems.
- **Empirical explanation of why $L_0$ beats weight-based sparsity on chaos**: The Kendall-$\tau$ diagnostic clearly demonstrates that weight-shrinking penalties create an inherent conflict between sparsity and high-accuracy nonlinear drift approximation on chaotic attractors, whereas binary input gating resolves this tension cleanly.
- **Drop-in post-training exterior confinement**: Adding a linear restoring force outside the training bounding box requires zero architectural changes during training yet provably enforces dissipativity and geometric ergodicity. This trick is immediately transferable to neural ODE/SDE climate emulators, fluid surrogates, and learned control simulators prone to long-horizon rollout blowup.

## Limitations & Future Work
- **Gap between global optimization theory and relaxed training**: All identifiability theorems assume an optimization oracle capable of globally minimizing a nonconvex combinatorial $L_0$ objective, whereas practice relies on Hard-Concrete relaxation and local Adam optimization; moreover, the finite-sample bound $\varepsilon_n$ contains $1/\delta$ and horizon-growing envelope factors, serving as a qualitative consistency guarantee rather than a tight sample-complexity rate.
- **Known delays, quadratic scaling, and deterministic drift**: The formulation assumes candidate lags $\tau_1,\dots,\tau_q$ are known and aligned with the observation grid rather than learned jointly; the driver tensor scales quadratically with state dimension ($O(D^2(q+1))$), requiring identifiable dimensionality reduction for high-dimensional physical fields; and the learned drift remains deterministic rather than fully probabilistic for rollout uncertainty quantification.
- **Lack of dedicated SDDE benchmarks**: As the authors note, existing comprehensive benchmarks (including Dysts and most of CausalDynamics) predominantly evaluate Markovian SDE/ODE systems, leaving systematic evaluation on real high-dimensional delayed physical systems as important future work.

## Related Work & Insights
- **vs AGL (Bellot et al., 2022; Wu et al., 2024)**: Bellot et al. prove local consistency of adaptive group lasso for Markovian SDEs—later extended empirically to SDDEs by Wu et al. without proofs—but AGL requires an initial consistent estimator and penalizes network weights. $L_0$-NDDE eliminates the initial estimator, rigorously extends identifiability to SDDEs, and outperforms AGL on both benchmarks.
- **vs C-NODE (Aliee et al., 2025) & PathReg (Aliee et al., 2022)**: C-NODE applies $L_1$ penalties without identifiability guarantees and allows downstream weights to compensate for small input weights; PathReg uses $L_0$ to sparsify input-output paths rather than input features, so it does not perform explicit driver selection. $L_0$-NDDE gates inputs directly, delivering both driver identification and accurate long-term dynamics.
- **vs Discrete-Time Causal Discovery (PCMCI+, DYNOTEARS, NGC, CUTS+)**: Discrete-time causal discovery methods rely on assumptions such as acyclicity or no instantaneous connections and frequently degenerate on continuous-time chaotic feedback systems (AUROC near 0.50); $L_0$-NDDE natively accommodates instantaneous bidirectional couplings and self-loops in continuous time.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First population and finite-sample $L_0$ identifiability and geometric ergodicity framework for stochastic delay differential equations, paired with a clean practical algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation across 14,000+ CausalDynamics systems and 40 Dysts chaotic systems with statistical significance tests and diagnostic analysis, though real high-dimensional delayed benchmarks remain limited.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally well-structured theory (complete with a proof dependency map), intuitive physical interpretations of assumptions, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes a strong theoretical foundation and practical baseline for achieving both interpretable causal driver recovery and physically consistent long-horizon dynamics in scientific ML.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Spectral-Guided Physical Dynamics Distillation](../../ICLR2026/physics/spectral-guided_physical_dynamics_distillation.md)
- [\[ICLR 2026\] RealPDEBench: A Benchmark for Complex Physical Systems with Real-World Data](../../ICLR2026/physics/realpdebench_a_benchmark_for_complex_physical_systems_with_real-world_data.md)
- [\[ICML 2025\] Erwin: A Tree-based Hierarchical Transformer for Large-scale Physical Systems](../../ICML2025/physics/erwin_a_tree-based_hierarchical_transformer_for_large-scale_physical_systems.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)
- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)

</div>

<!-- RELATED:END -->
