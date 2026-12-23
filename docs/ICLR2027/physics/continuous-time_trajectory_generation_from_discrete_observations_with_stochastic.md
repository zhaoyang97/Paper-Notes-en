---
title: >-
  [Paper Note] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity
description: >-
  [ICLR 2027][Physics & Scientific Computing][Probability Flow] PhiBE-Flow introduces a model-free, score-free variational objective using short-time increments to learn SDE-induced probability velocity fields directly from discrete observations, with convergence guarantees and strong gains on Navier–Stokes dynamics and KTH video generation.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Continuous-Time Trajectory Generation
  - Probability Flow
  - Stochastic Differential Equations
date: 2026-12-19
content_hash: 3d2500053b3b781f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/) for clean math rendering, diagrams, and cross-venue search.

# Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity

**Conference**: ICLR 2027  
**arXiv**: [2609.32026](https://arxiv.org/abs/2609.32026)  
**OpenReview**: [https://openreview.net/forum?id=2xgXkok1NY](https://openreview.net/forum?id=2xgXkok1NY)  
**Code**: [https://github.com/R1fe/PhiBE-Flow](https://github.com/R1fe/PhiBE-Flow)  
**Area**: Physics & Scientific Computing  
**Keywords**: continuous-time trajectory generation, stochastic differential equations, probability flow, PhiBE, score-free variational objective  
**Web**: [https://en.papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/](https://en.papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/)  

## TL;DR
This paper proposes PhiBE-Flow, a model-free and score-free framework that combines Fokker–Planck integration by parts with short-time increment estimates to learn SDE-induced probability velocity fields directly from discrete observations, establishing time-discretization and finite-sample convergence bounds while outperforming MCVD and PFI on 2D stochastic Navier–Stokes dynamics and KTH video generation (reducing standard FVD from 280.1 to 227.5).

## Background & Motivation
Physical systems in mechanics, fluid dynamics, and visual scenes evolve continuously in physical time and often exhibit stochastic or chaotic behavior, yet in practice we only observe their states at discrete timestamps. Mainstream generative approaches either learn discrete frame-to-frame transitions autoregressively (using RNNs or Transformers) or construct auxiliary bridge processes—such as diffusion models, flow matching, stochastic interpolants, and Föllmer processes—between consecutive observations. Although effective at capturing predictive uncertainty, these auxiliary paths operate along artificial noising or transport schedules rather than true physical time, often producing visually sharp frames that violate multiscale physical statistics or coherent continuous motion.

Neural ODEs and SDEs aim to model continuous-time dynamics directly, yet in data-driven stochastic systems the underlying drift and diffusion coefficients are unknown. Even if one avoids simulating stochastic paths by targeting the deterministic probability-flow ODE that shares the same time-dependent marginal densities, the corresponding velocity field still depends on the unknown time-varying density score $\nabla_x \log \rho(x, t)$. Separately estimating drift, diffusion, and score—or backpropagating through numerical SDE solvers during training—scales poorly to high-dimensional systems.

Drawing on PhiBE (PDE-based Bellman Equation), which extracts local transition dynamics from short-time increments without fitting a full parametric SDE, the paper bypasses both coefficient identification and score estimation in a single step. **Core idea: rewrite the Fokker–Planck equation as a probability-flow continuity equation, eliminate the unknown density score via integration by parts, and substitute first-order PhiBE short-time increment moments for the unknown drift and diffusion covariance to obtain a model-free, score-free variational objective (PhiBE-Flow) for learning continuous-time probability velocity fields directly from discrete observations.**

## Method

### Overall Architecture
Given discrete trajectory snapshots sampled from an unknown Itô SDE, PhiBE-Flow learns a deterministic time-dependent velocity field $v_\theta(x, t)$ whose ODE trajectories $\dot{X}_t = v_\theta(X_t, t)$ match the true stochastic system's marginal density $\rho(x, t)$ at every physical time $t$. During training, the framework forms first- and second-order finite increments from consecutive observation pairs—either directly in state space or inside a compact autoencoder latent space for visual data—and minimizes a simulation-free, score-free empirical variational loss. At inference time, starting from an initial state, continuous-time trajectories are generated by numerically integrating the learned ODE (e.g., via forward Euler), followed by decoding back to pixel space for image and video tasks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Observation Trajectories<br/>(State Space / Latent Space)"] --> B["Score-Free Probability-Flow Reformulation<br/>Fokker-Planck → Continuity Eq. + Integration by Parts"]
    B --> C["PhiBE Empirical Objective from Short-Time Increments<br/>Replace Unknown Drift & Diffusion with Local Moments"]
    C --> D["Deterministic Velocity Field Training<br/>Simulation-Free · Single Forward & Jacobian Pass"]
    D --> E["Continuous-Time ODE Rollout<br/>Forward Integration (+ Decoder for Visual Data)"]
```

### Key Designs

**1. Score-Free Probability-Flow Reformulation: eliminating the unknown density score via integration by parts**

For an Itô SDE with unknown drift $b(x)$ and diffusion covariance $\Sigma(x) = \sigma(x)\sigma(x)^\top$, the marginal density $\rho(x, t)$ obeys the Fokker–Planck equation. Using $\nabla_x \rho = \rho \nabla_x \log \rho$, this PDE can be written as the continuity equation $\partial_t \rho + \nabla_x \cdot (\rho v) = 0$, which defines the exact deterministic probability velocity sharing the SDE's marginal distributions:

$$v(x, t) = b(x) - \frac{1}{2}\Sigma(x)\nabla_x \log \rho(x, t) - \frac{1}{2}\nabla_x \cdot \Sigma(x)$$

Directly minimizing the $L^2$ discrepancy between $v_\theta$ and $v$ is intractable because $\nabla_x \log \rho(x, t)$ is unknown. By expanding the squared loss, dropping terms independent of $\theta$, and applying spatial integration by parts to the score-dependent cross term, the authors shift the spatial derivative from the unknown density onto the differentiable neural velocity field $\nabla_x v_\theta$, yielding an equivalent score-free population objective:

$$\min_{\theta} \int_0^T \mathbb{E}_{X_t \sim \rho(\cdot, t)} \Big[\|v_\theta(X_t, t)\|^2 - 2 v_\theta(X_t, t)\cdot b(X_t) - \Sigma(X_t) : \nabla_x v_\theta(X_t, t)\Big]\,dt$$

This removes the need for a separate score network or artificial noising schedule, preventing two-stage estimation error accumulation.

**2. PhiBE Empirical Objective from Short-Time Increments: model-free substitution for unknown drift and diffusion**

Although score-free, the population objective above still depends on the unknown drift $b(x)$ and diffusion covariance $\Sigma(x)$. Following PhiBE theory, for a small sampling interval $\Delta t$, the conditional first moment $\frac{1}{\Delta t}\mathbb{E}[X_{t+\Delta t}-X_t\mid X_t=x]$ and raw second moment $\frac{1}{\Delta t}\mathbb{E}[(X_{t+\Delta t}-X_t)(X_{t+\Delta t}-X_t)^\top\mid X_t=x]$ approximate $b(x)$ and $\Sigma(x)$ up to $O(\Delta t)$ error. Plugging these estimators into the score-free objective and replacing conditional expectations with observed state increments $\Delta x_i^{(k)} = x_{t_{i+1}}^{(k)} - x_{t_i}^{(k)}$ yields the empirical PhiBE-Flow loss:

$$\widehat{\mathcal{J}}(\theta) = \frac{1}{N N_t}\sum_{i=0}^{N_t - 1}\sum_{k=1}^{N}\left[\|v_\theta(x_{t_i}^{(k)}, t_i)\|^2 - 2 v_\theta(x_{t_i}^{(k)}, t_i)\cdot \frac{\Delta x_i^{(k)}}{\Delta t_i} - \frac{1}{\Delta t_i}\Delta x_i^{(k)\top}\nabla_x v_\theta(x_{t_i}^{(k)}, t_i)\Delta x_i^{(k)}\right]$$

Training is therefore completely model-free and simulation-free: each update only requires consecutive observation pairs and the Jacobian of $v_\theta$, avoiding numerical SDE integration during optimization. When a system is known to have constant isotropic diffusion $\sigma^2 I_d$, the covariance-weighted Jacobian term simplifies further to the divergence $\sigma^2 \nabla_x \cdot v_\theta$.

**3. Latent-Space Adaptation & Continuous-Time ODE Rollout: scaling from low-dimensional physics to high-dimensional video**

Evaluating Jacobian quadratic forms directly in pixel space is computationally costly and operates on poorly structured manifolds. PhiBE-Flow addresses this by running the identical objective in a compact latent space. For image-based double-pendulum dynamics, a geometry-preserving encoder maps $32\times 32$ frames to 3D latent positions, which are augmented with finite-difference velocities to form a 6D dynamical state (with Gaussian noise $\sigma=0.3$ injected during decoder training to improve rollout robustness). For KTH videos, a pretrained VQGAN compresses $64\times 64$ frames into $4\times 8\times 8$ latents. Once trained, future trajectories are produced by integrating $\dot{X}_t = v_\theta(X_t, t)$ with forward Euler and decoding latent states back to frames.

**4. Dual-Error Convergence Guarantees: quantifying the discretization–sample trade-off**

The authors decompose velocity estimation error into time-discretization (PhiBE population approximation) error and finite-sample statistical error. Under local smoothness and second-order semigroup expansion assumptions, the first-order PhiBE velocity bias is $O(\Delta t)$, which yields an exponential trajectory bound via Grönwall's inequality. For fixed linear-basis models $\mathcal{V}_p$ (including networks with frozen hidden features), Bernstein concentration across $N$ independent trajectories—without assuming independence within each trajectory—establishes an $O\big(\sqrt{p\log(2p/\delta)/(N\Delta t)}\big)$ statistical rate. Combining both bounds gives:

$$\|v_N - v\|_{L^2(\mu_L;\Omega)} \le L_v \Delta t + C_{\mathcal{V}}\sqrt{\frac{p\log(2p/\delta)}{N\Delta t}} + o(\Delta t)$$

This makes explicit the bias–variance trade-off in $\Delta t$: finer temporal sampling reduces discretization bias but amplifies finite-sample variance via the $1/\Delta t$ scaling, requiring more trajectories $N$ to compensate.

### Loss & Training
All tasks optimize the empirical PhiBE-Flow objective $\widehat{\mathcal{J}}(\theta)$ with task-appropriate velocity parameterizations: per-step affine fields $v_{\theta_i}(x)=A_i x + \mu_i$ solved in closed form via normal equations for the non-reversible OU process; a 5-layer MLP (width 50) for the reversible OU process; a residual MLP (2 residual blocks, hidden width 256, Adam, 50 epochs) with learning rate $10^{-3}$ in double-pendulum state space and $10^{-4}$ in latent space; and a pretrained RIVER VQGAN autoencoder for KTH latent-space video modeling.

## Key Experimental Results

### Main Results
Quantitative comparison on KTH human action video generation ($64\times 64$ frames, 2,391 sequences, 80/20 split) against diffusion baseline MCVD and stochastic-interpolant/Föllmer baseline PFI (standard metrics compare against original ground-truth frames; adjusted metrics compare against autoencoder-reconstructed ground truth):

| Method | Std. MSE ($\times 10^{-2}$) ↓ | Std. FVD ↓ | Std. PSNR ↑ | Std. SSIM ↑ | Adj. MSE ($\times 10^{-2}$) ↓ | Adj. FVD ↓ | Adj. PSNR ↑ | Adj. SSIM ↑ |
|--------|------|------|------|------|------|------|------|------|
| MCVD | 0.8550 | 307.3 | 20.68 | 0.6986 | – | – | – | – |
| PFI | 0.6637 | 280.1 | 21.78 | 0.7254 | 0.6576 | 247.1 | 21.82 | 0.7372 |
| **PhiBE-Flow** | **0.4405** | **227.5** | **23.56** | **0.7663** | **0.4305** | **192.7** | **23.66** | **0.7800** |

### Cross-System Evaluation & Convergence Scaling
The paper does not include a component-removal ablation table; instead, it validates the framework across four systems of increasing complexity alongside empirical convergence scaling:

| System | State / Latent Representation | Velocity Model | Key Outcome |
|--------|-------------------------------|----------------|-------------|
| 2D OU Process (Non-reversible / Reversible) | $\mathbb{R}^2$ | Per-step closed-form affine / 5-layer MLP | Accurately reproduces persistent circulating probability currents under broken detailed balance; global $L^2$ velocity error decays as $O(N_t^{-1})$ with temporal resolution and $O(N^{-1/2})$ with trajectory count $N$ |
| Stochastic Double Pendulum (Acrobot) | 4D state / 6D geometry-preserving latent ($32\times 32$ images) | Residual MLP (2 blocks, width 256) | Tracks nonlinear evolution of joint angles and angular velocities in both state space and latent visual space while preserving two-link geometry |
| 2D Stochastic Navier–Stokes | $128\times 128$ vorticity grid (1,000 trajectories, $\Delta t=0.5$) | Neural velocity field | Smaller spatial error maps than MCVD and PFI; enstrophy spectrum stays closest to ground truth across wavenumbers, especially at high-frequency small scales |
| KTH Video Generation | $64\times 64$ frames → $4\times 8\times 8$ VQGAN latents | Latent probability velocity field | Cuts standard FVD by 52.6 (-18.8%) and standard MSE by 33.6% relative to PFI, with visibly reduced human-body drift over the rollout horizon |

### Key Findings
- **Empirical scaling matches theory**: On the reversible 2D OU process, varying $N_t \in [10, 2560]$ at fixed $N_x = 30{,}000$ yields an $O(N_t^{-1})$ decay in global $L^2$ velocity error, while varying $N_x \in [100, 51200]$ at fixed $N_t = 3{,}000$ yields an $O(N^{-1/2})$ decay, aligning with the $O(\Delta t) + O(N^{-1/2})$ rates in Corollary 1.
- **Capturing non-equilibrium probability currents**: In the non-reversible OU process where drift and diffusion matrices do not commute, the marginal distribution converges to a stationary Gaussian while maintaining nonzero circulating probability currents; PhiBE-Flow faithfully recovers these closed elliptic probability-flow orbits.
- **Multiscale physical fidelity and temporal stability**: On 2D stochastic Navier–Stokes vorticity fields, MCVD suffers severe high-frequency energy dissipation and PFI drifts at small scales, whereas PhiBE-Flow preserves the enstrophy spectrum across scales and translates that stability to reduced motion drift on KTH videos.

## Highlights & Insights
- **Single-step synthesis of integration by parts and PhiBE moments**: Rather than learning a score network or fitting drift and diffusion separately, PhiBE-Flow transfers spatial derivatives onto $v_\theta$ via integration by parts and substitutes local finite-difference moments, yielding a remarkably clean, simulation-free loss grounded directly in the Fokker–Planck equation.
- **Modeling physical time instead of artificial bridge time**: Diffusion and stochastic interpolant baselines transport states along auxiliary pseudo-time schedules between frames, whereas PhiBE-Flow learns the probability velocity directly in physical time $t$, enabling continuous-time querying at arbitrary intermediate timestamps.
- **Reusable latent phase-space construction**: Pairing a geometry-preserving encoder with finite-difference latent velocities and noisy-latent decoder training (demonstrated on rendered double-pendulum videos) offers a practical recipe for lifting raw visual observations into second-order dynamical spaces.

## Limitations & Future Work
- **Underlying SDE assumption**: PhiBE-Flow assumes the observed process admits a Markovian Itô SDE representation, which may not hold for real-world temporal sequences exhibiting long-range non-Markovian memory, external interventions, or discontinuous jumps.
- **High-dimensional Jacobian cost and autoencoder bottleneck**: Computing $\Delta x^\top \nabla_x v_\theta \Delta x$ in high-dimensional ambient spaces is expensive, making visual tasks heavily dependent on the geometric and dynamical fidelity of a pretrained autoencoder—whose reconstruction error caps overall quality (visible in the ~35 FVD gap between standard and adjusted KTH metrics).
- **Limited benchmark scale and ablations**: KTH is a small, low-resolution ($64\times 64$) dataset with simple backgrounds; evaluation on modern high-resolution physical video benchmarks, along with runtime comparisons, architecture details for Navier–Stokes/KTH, and ablations on $\Delta t$ sensitivity or removing the second-order diffusion term, remains absent.
- **Scope of theoretical guarantees**: The finite-sample convergence rate (Theorem 2) applies only to fixed linear-basis models rather than jointly trained deep neural networks, and the overall bound measures velocity error at observation times without directly bounding rolled-out trajectory error for the learned field.

## Related Work & Insights
- **vs Diffusion-based Video Prediction (e.g., MCVD)**: MCVD generates future frames via conditional denoising along an artificial diffusion timeline, which captures frame-level diversity but does not explicitly model physical-time evolution, leading to high-frequency energy loss on Navier–Stokes and higher drift on KTH.
- **vs Stochastic Interpolants & Föllmer Processes (e.g., PFI)**: PFI constructs stochastic bridges between consecutive snapshots for probabilistic forecasting, yet its auxiliary transport dynamics need not coincide with the physical SDE; PhiBE-Flow directly estimates the SDE-induced probability velocity and outperforms PFI on both Navier–Stokes enstrophy spectra and all KTH metrics.
- **vs Neural SDEs / Latent SDEs (e.g., Stochastic Adjoint, SDE Matching)**: Neural SDE methods explicitly parameterize drift and diffusion and often require expensive stochastic trajectory simulation or variational inference during training; PhiBE-Flow avoids both coefficient identification and SDE simulation by directly learning the deterministic probability flow, though it outputs deterministic probability-flow trajectories rather than individual stochastic sample paths.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combining Fokker–Planck integration by parts with PhiBE short-time moments produces an elegant, mathematically grounded model-free and score-free probability-flow objective.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers a logical progression from analytical OU and double pendulum to 2D Navier–Stokes and KTH videos, but the video benchmark is small and fine-grained ablations/architecture details are thin.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, crisp mathematical exposition, and thorough proofs in the appendix.
- Value: ⭐⭐⭐⭐☆ Provides a clean, simulation-free alternative for learning continuous-time stochastic dynamics from discrete snapshots, with strong relevance to scientific ML and physically consistent generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)
- [\[ICLR 2027\] OxiGen: Oxidation-State-Aware Crystal Generation](oxigen_oxidation-state-aware_crystal_generation.md)
- [\[AAAI 2027\] Q-REM: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation](../../AAAI2027/physics/q-rem_hybrid_quantum-conditioned_physics-aware_latent_diffusion_for_continuous_r.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2026\] CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators](../../ICLR2026/physics/cfo_learning_continuous-time_pde_dynamics_via_flow-matched_neural_operators.md)

</div>

<!-- RELATED:END -->
