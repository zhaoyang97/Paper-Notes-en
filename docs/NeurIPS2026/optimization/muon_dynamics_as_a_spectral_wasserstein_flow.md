---
title: >-
  [Paper Note] Muon Dynamics as a Spectral Wasserstein Flow
description: >-
  [NeurIPS 2026][optimization][Muon] Establishes a rigorous mean-field framework connecting spectrally normalized optimizers like Muon to metric gradient flows under Spectral Wasserstein transport distances.
tags:
  - NeurIPS 2026
  - optimization
  - Muon
  - Wasserstein Flow
  - Mean-Field Dynamics
date: 2026-10-30
content_hash: 11f0e30d292459ce
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/muon_dynamics_as_a_spectral_wasserstein_flow/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/muon_dynamics_as_a_spectral_wasserstein_flow/) for clean math rendering, diagrams, and cross-venue search.

# Muon Dynamics as a Spectral Wasserstein Flow

**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/muon_dynamics_as_a_spectral_wasserstein_flow/](https://en.papernotes.org/NeurIPS2026/optimization/muon_dynamics_as_a_spectral_wasserstein_flow/)  

> English edition. Translated from the original Chinese review, aligned with project glossary, and reviewed for technical precision.

**Conference**: NeurIPS 2026  
**arXiv**: [2604.04891](https://arxiv.org/abs/2604.04891)  
**OpenReview**: [https://openreview.net/forum?id=sqPfZgXVES](https://openreview.net/forum?id=sqPfZgXVES)  
**Code**: [https://github.com/gpeyre/muon-dynamics](https://github.com/gpeyre/muon-dynamics)  
**Area**: Optimization  
**Keywords**: Muon optimizer, Spectral Wasserstein distance, mean-field dynamics, gradient flows, linear minimization oracle

## TL;DR
This paper establishes a rigorous infinite-width mean-field mathematical framework for spectrally normalized optimizers such as Muon by introducing monotone spectral gauges on positive semidefinite cones to define Spectral Wasserstein distances, proving that the normalized mean-field PDE is fundamentally a curve of maximal slope gradient flow under this transport metric.

## Background & Motivation
In the pre-training of large deep neural networks and large language models, gradient normalization and spectrally normalized optimizers—with Muon serving as the prominent example—have demonstrated superior training stability and convergence speed over standard Euclidean gradient descent (SGD/Adam). By leveraging polar decomposition or Newton-Schulz iterations on momentum gradients to compute orthogonal polar factor updates, Muon replaces the Euclidean geometry of the parameter space with a matrix-aware spectral geometry adapted to parameter blocks. However, existing theoretical analyses of such optimizers have remained largely confined to finite-dimensional, discrete-time, or heuristic preconditioning regimes, lacking a self-consistent variational and geometric foundation capable of covering modern over-parameterized infinite-width networks in the continuous-time limit.

Classical mean-field analyses of over-parameterized two-layer networks represent network weights as probability measures on the parameter space, characterizing neuronal continuous evolution as gradient flows over the classical Wasserstein space ($\mathsf{W}_2$). Nevertheless, the tangent velocity action in classical $\mathsf{W}_2$ geometry is governed by the kinetic energy of the velocity field (the $L^2$ norm of velocity or the trace of displacement covariance), which naturally induces isotropic Euclidean steepest descent. As a consequence, it cannot account for the operator norm constraints imposed by Muon-type algorithms or their dynamic modulation of the parameter covariance spectrum.

To bridge this foundational gap between matrix optimization and optimal transport, this paper departs from the conventional assumption that transport costs must be additive over point-to-point Euclidean distances, and instead defines matrix norms directly on the global displacement covariance matrix. **The core idea is to introduce monotone spectral gauges $\gamma$ on the positive semidefinite matrix cone to construct coupling-based Spectral Wasserstein distances $\mathsf{W}_\gamma$, prove their equivalence to dynamic Benamou-Brenier formulations, and rigorously identify the Muon mean-field continuity PDE as a curve of maximal slope gradient flow over probability measures.**

## Method

### Overall Architecture
The theoretical framework developed in this paper proceeds along a bottom-up pipeline: "matrix spectral normalization $\to$ Measure Linear Minimization Oracle (Measure-LMO) $\to$ normalized mean-field continuity PDE $\to$ static Spectral Wasserstein distance $\to$ dynamic Benamou-Brenier variational equivalence and measure gradient flows."

In the overall process, given an objective functional $\mathcal{F}(\mu)$, the first variation from classical Euclidean calculus yields the Wasserstein force field $g_\mu(x) = \nabla_x \frac{\delta\mathcal{F}}{\delta\mu}(x)$. Under spectral geometry, the force field $g_\mu$ no longer directly serves as the velocity, but acts as a cotangent vector fed into the Measure-LMO $\mathcal{J}_\gamma^\mu$. This oracle solves a finite-dimensional semidefinite matrix optimization problem based on the force second-moment covariance $S_g$ and outputs the spectrally modified velocity field $v_t(x)$ that drives particle evolution. Simultaneously, static transport induces a robust optimal transport distance via convex duality and minimax theorems, establishing a complete variational loop with the dynamic momentum action.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Empirical particles or measure state μ<br/>and objective functional ℱ(μ)"] --> B["Spectral gauges and matrix linear minimization oracle<br/>define monotone gauge γ and block descent direction"]
    B --> C["Finite-dimensional reduced Measure-LMO<br/>compute optimal spectral velocity field via covariance S_g"]
    C --> D["Normalized mean-field continuity PDE<br/>∂_t μ_t + div(μ_t v_t) = 0 drives particle transport"]
    D --> E["Static Spectral Wasserstein robust transport geometry<br/>minimax theorem and cost-robust metric W_γ"]
    E --> F["Dynamic Benamou-Brenier equivalence & gradient flow<br/>curve of maximal slope and energy dissipation identity"]
```

### Key Designs

**1. Spectral gauges and matrix linear minimization oracle: aligning parameter block descent with spectral norms**

Traditional Euclidean gradient descent applies fixed quadratic regularizers, causing update steps and directions to be overly sensitive to the anisotropic spread of singular values in matrix parameter blocks. To tailor optimization to matrix geometry, this paper considers a monotone gauge $\gamma$ on the cone of positive semidefinite symmetric matrices $\mathbb{S}_+^d$ (satisfying $\gamma(S) \leq \gamma(S')$ whenever $0 \preceq S \preceq S'$), inducing a matrix norm $\mathrm{N}(V) \coloneqq \gamma(V^\top V)^{1/2}$ on $\mathbb{R}^{n \times d}$. Based on this norm, the optimal descent direction is formalized as a Linear Minimization Oracle (LMO):

$$\mathrm{J}_\gamma(G) \in \operatorname*{argmin}_{V} \left\{ \langle G, V \rangle_F + \frac{1}{2}\mathrm{N}(V)^2 \right\}$$

When parameterized by the Schatten $p$-gauge $\gamma_p(S) = \|\lambda(S)\|_{\ell_p}$, dual exponents reveal a rich family of interpolations: $p=1$ (trace norm) yields $\mathrm{J}_{\gamma_1}(G) = -G$, exactly recovering the classical gradient flow; while $p=\infty$ (operator norm / maximum eigenvalue) yields $\mathrm{J}_{\gamma_\infty}(G) = -\|G\|_{S_1} U W^\top = -\operatorname{tr}((G^\top G)^{1/2}) G (G^\top G)^{\dagger/2}$, matching the nuclear-norm-scaled partial polar factor update of Muon. This variational LMO formulation provides the foundational link between discrete algorithms and continuum mechanics.

**2. Finite-dimensional reduced Measure-LMO: resolving the infinite-dimensional velocity selection**

As model width approaches infinity, the neural network state becomes a probability measure $\mu \in \mathcal{P}_2(\mathbb{R}^d)$, and the action norm of an admissible velocity field $v \in L^2(\mu; \mathbb{R}^d)$ is given by $\mathcal{N}_\mu(v)^2 \coloneqq \gamma\left(\int v(x)v(x)^\top d\mu(x)\right)$. Because directly solving the infinite-dimensional variational problem $\mathcal{J}_\gamma^\mu(g) \in \operatorname*{argmin}_v \left\{ \int g \cdot v \, d\mu + \frac{1}{2}\mathcal{N}_\mu(v)^2 \right\}$ is analytically challenging, the paper proves that this problem can be rigorously compressed into a finite-dimensional matrix optimization over the range of the force covariance $S_g \coloneqq \int g(x)g(x)^\top d\mu(x)$.

By decomposing operators via polar decomposition and orthogonal projectors, the optimal velocity field is proven to take the explicit form $\mathcal{J}_\gamma^\mu(g)(x) = A_g^\top S_g^{\dagger/2} g(x)$, where $A_g$ solves a finite-dimensional convex program. In particular, at the Muon endpoint ($p=\infty$), the canonical selector and its resulting velocity covariance satisfy:

$$\mathcal{J}_{\gamma_\infty}^\mu(g)(x) = -\operatorname{tr}(S_g^{1/2}) S_g^{\dagger/2} g(x), \qquad \int v v^\top d\mu = \operatorname{tr}(S_g^{1/2})^2 P_g$$

where $P_g$ is the orthogonal projector onto $\operatorname{range}(S_g)$. This mechanism exposes the core macroscopic effect of Muon dynamics in mean-field space: rather than restricting motion along a single dominant eigenvector, it equalizes and whitens the velocity covariance across the entire active subspace of forces, serving as the continuous analogue of matrix orthogonalization.

**3. Static Spectral Wasserstein robust transport geometry: establishing metrics via minimax duality**

To determine whether the normalized continuity equation represents a metric gradient flow, one must first equip the space of probability measures with an intrinsic distance. The paper introduces the static Spectral Wasserstein transport cost:

$$\mathsf{W}_\gamma(\mu, \nu)^2 \coloneqq \inf_{\pi \in \Pi(\mu, \nu)} \gamma\left( \int_{\mathbb{R}^d \times \mathbb{R}^d} (y-x)(y-x)^\top d\pi(x, y) \right)$$

Unlike classical Wasserstein distances that integrate scalar squared Euclidean distances, $\mathsf{W}_\gamma$ evaluates the spectral gauge $\gamma$ on the global displacement covariance tensor $\Sigma_\pi$ under the coupling $\pi$. To overcome difficulties in proving the triangle inequality in the static setting, the paper leverages the compact convex representing set $\mathcal{K}_\gamma \subset \mathbb{S}_+^d$ of monotone gauges and applies Sion's minimax theorem to swap infimum and maximum, yielding a cost-robust transport formulation:

$$\mathsf{W}_\gamma(\mu, \nu)^2 = \max_{Q \in \mathcal{K}_\gamma} \inf_{\pi \in \Pi(\mu, \nu)} \int (y-x)^\top Q (y-x) d\pi(x, y) = \max_{Q \in \mathcal{K}_\gamma} \mathsf{W}^Q(\mu, \nu)^2$$

This formulation reveals that $\mathsf{W}_\gamma$ acts as an adversarial game finding the worst-case quadratic metric $Q \in \mathcal{K}_\gamma$. For Muon ($p=\infty$), $\mathcal{K}_{\gamma_\infty} = \{Q \succeq 0: \operatorname{tr}(Q) = 1\}$, meaning that transport cost is determined along the principal eigenvector of the displacement covariance.

**4. Dynamic Benamou-Brenier equivalence and gradient flows: closing the mean-field energy dissipation loop**

With the static metric established, the critical step is proving that microscopic kinetic action along continuity trajectories matches macroscopic static transport. Under the monotonicity of $\gamma$, the paper formulates the dynamic Benamou-Brenier action:

$$\mathsf{W}_\gamma^{\mathrm{BB}}(\mu_0, \mu_1)^2 \coloneqq \inf_{(\mu_t, v_t)} \int_0^1 \gamma\left( \int v_t(x) v_t(x)^\top d\mu_t(x) \right) dt$$

Using superposition principles for the continuity equation and conditional Jensen inequalities, the paper proves the exact static-dynamic equivalence $\mathsf{W}_\gamma^{\mathrm{BB}}(\mu_0, \mu_1) = \mathsf{W}_\gamma(\mu_0, \mu_1)$ and characterizes constant-speed geodesics $\mu_t = ((1-t)x + ty)_\# \pi^*$. Furthermore, by combining first-order transport Taylor expansions with dual norm pairings, the measure trajectory $\mu_t$ is proven to be a curve of maximal slope for the objective $\mathcal{F}$ in $(\mathcal{P}_2(\mathbb{R}^d), \mathsf{W}_\gamma)$, satisfying the sharp energy dissipation identity almost everywhere:

$$\frac{d}{dt}\mathcal{F}(\mu_t) = -\mathcal{N}_{\mu_t}^*(g_t)^2 = -|\mu'|_\gamma(t)^2 = -|\partial\mathcal{F}|_\gamma(\mu_t)^2$$

This anchors the continuous-time Muon dynamics firmly within the Ambrosio-Gigli-Savaré metric gradient flow theory.

### Loss & Training
Under the mean-field parameterization, two-layer networks have the predictor $H_\mu(z) = \int_{\mathbb{R}^d} \phi(z, x) d\mu(x)$ and risk $\mathcal{F}(\mu) = \frac{1}{2} \int |H_\mu(z) - y^*(z)|^2 d\rho(z)$. The continuous evolution follows the nonlinear transport PDE:

$$\partial_t \mu_t + \operatorname{div}\left( \mu_t \mathcal{J}_\gamma^{\mu_t}(g_{\mu_t}) \right) = 0, \qquad g_{\mu_t}(x) = \nabla_x \frac{\delta \mathcal{F}}{\delta \mu}(x)$$

In computational simulations, particle systems are discretized using forward Euler integration $X_{k+1} = X_k + \tau \mathrm{J}_\gamma(\nabla \mathrm{F}(X_k))$, equipped with Frobenius norm step caps on the particle update matrix to safeguard against numerical instability.

## Key Experimental Results

### Main Results
The paper conducts numerical simulations across two-layer ReLU MLPs, Gaussian linear networks, shallow multi-head attention models, and Maximum Mean Discrepancy (MMD) particle flows, contrasting Euclidean transport ($p=1$) with Muon spectral transport ($p=\infty$) in the mean-field regime.

Table 1 summarizes the experimental architectures, nominal clocks, and numerical safeguards (extracted from Table 1 and Appendix G of the paper):

| Task Setting | Particles / Measure Size $n$ | Step Counts $(p=1, p=\infty)$ | Nominal Step $\Delta t_1$ | Nominal Step $\Delta t_\infty$ | Step Cap (Frobenius) | Coordinate Guard |
|---|---|---|---|---|---|---|
| Two-layer ReLU MLP | 1920 neurons | (2000, 2000) | 75 | 50 | 0.20 | $\pm 30$ |
| Shallow Multi-head Attention | 200 heads ($d=48$) | (960, 480) | 100 | 180 | 0.45 | $\pm 10$ |
| MMD Energy Distance Flow | 200 particles | (6000, 6000) | 5.0 | 3.2 | None | None |

### Ablation Study
Focusing on centered Gaussian linear two-layer networks under different Schatten gauges $p \in \{1, 2, 4, \infty\}$, the paper evaluates mode coupling and finite-time rank-loss dynamics:

| Metric Geometry | Spectral Exponent $q$ | Modal Interaction Mode | Rank-Loss Residual Bound $R_{p, 1}$ | Covariance Trajectory Behavior |
|---|---|---|---|---|
| $p=1$ (Classical $\mathsf{W}_2$ / Trace) | $q=2$ | Decoupled; modes evolve independently | $R_{1, 1} \to \infty$ (no finite-time rank loss) | Isotropic shrinkage; strictly positive definite |
| $p=2$ (Frobenius intermediate) | $q=4/3$ | Global spectral norm coupling | $R_{2, 1} = 0.400$ | Preferred decay directions; modal competition |
| $p=4$ (Higher Schatten order) | $q=8/7$ | Strong spectral norm coupling | $R_{4, 1} \simeq 0.252$ | Accelerated collapse of secondary singular values |
| $p=\infty$ (Operator norm / Muon) | $q=1$ | Maximal coupling; projected whitening | $R_{\infty, 1} = 0.200$ | Finite-time rank loss; boundary continuation |

### Key Findings
- **Spectral whitening induces isotropic transverse expansion**: In MMD flow experiments, operator-norm geometry ($p=\infty$) exhibits prominent early transverse coordination across particles. This stems from the canonical selector amplifying small transverse force components via $\operatorname{tr}(S_g^{1/2})/\sqrt{\lambda_i}$, whitening the velocity covariance across the active subspace.
- **Cross-mode coupling in Gaussian linear networks**: For all $p > 1$, different weight modes interact through the global normalization constant $\mathcal{N}_t$. When target residuals exceed critical thresholds, shrinking modes collapse to zero eigenvalue in finite time and continue along the boundary of the positive semidefinite cone.
- **Sparsity-dependent attention convergence**: In shallow attention experiments, varying softmax temperatures between dense ($N_{\text{eff}} \approx 16$) and sparse ($N_{\text{eff}} \approx 2.1$) regimes produces distinct loss profiles between $p=1$ and $p=\infty$, illustrating how spectral normalization adapts to extreme values in attention activations.

## Highlights & Insights
- **Elevating discrete matrix heuristics to continuum geometry**: Rather than treating Muon as an ad-hoc preconditioned gradient descent method, this work shows that matrix spectral normalization reflects the intrinsic steepest-descent geometry of Spectral Wasserstein transport distances.
- **Sion minimax duality for non-additive costs**: By pairing non-additive matrix outer-product costs with dual semidefinite sets $\mathcal{K}_\gamma$, the paper overcomes nonconvexity barriers in dynamic-static equivalence and recovers extensions of the Bures metric on covariance matrices.
- **Closed-form Gaussian moment reductions**: The paper proves that affine force fields preserve the Gaussian distribution family under spectral flows, reducing infinite-dimensional mean-field PDEs to tractable finite-dimensional matrix ODE systems on moments.

## Limitations & Future Work
- **Theoretical scope and regularity assumptions**: The gradient flow theorem (Theorem 5.1) operates as a verification result on existing smooth curves. It does not establish global PDE well-posedness for non-smooth neural activations (such as ReLU kinks), nor does it account for momentum buffers and stochastic batch noise.
- **Gap with practical implementations**: Practical Muon implementations rely on 5-step Newton-Schulz polynomial iterations rather than exact polar factors, and combine heavy momentum with decoupled weight decay, whereas this work analyzes an idealized continuous-time deterministic model.
- **Future directions**: Extending the framework to second-order phase-space dynamics (Langevin / Kramers spectral equations) incorporating momentum; deriving non-asymptotic concentration bounds for finite-particle discretizations.

## Related Work & Insights
- **vs. Classical Wasserstein Mean-Field Flows (Chizat & Bach 2018; Mei et al. 2018)**: Classical setups rely on $\mathsf{W}_2$ metrics where kinetic energy is measured by the trace norm ($L^2$), corresponding to standard gradient descent; this work generalizes to arbitrary monotone spectral gauges, incorporating operator-norm optimization.
- **vs. Subspace Robust Wasserstein Distances (Paty & Cuturi 2019)**: The subspace robust distance corresponds to the special case of $\mathsf{W}_\gamma$ when $\gamma$ is chosen as a Ky Fan $k$-norm; this paper generalizes the setting to general convex monotone gauges and establishes the link to continuous mean-field PDEs.
- **vs. Weak Optimal Transport (Gozlan et al. 2017; Backhoff-Veraguas et al. 2019)**: Weak transport addresses general non-additive coupling costs; this work tailors the formulation to displacement covariances, providing complete Benamou-Brenier dynamic equivalences and Gaussian closure algebras.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first rigorous theoretical connection between spectrally normalized matrix optimizers and measure-level Spectral Wasserstein geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive numerical explorations across MMD, MLPs, Gaussian reductions, and multi-head attention highlighting geometric mechanisms.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary mathematical rigor, transparent physical intuition, and seamless progression of concepts.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational geometric language and mathematical apparatus for understanding modern matrix-normalized optimizers in deep learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Intrinsic Muon: Spectral Optimization on Riemannian Matrix Manifolds](intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds.md)
- [\[NeurIPS 2026\] Move on Muon: A Hamiltonian Probability Gradient Flow Perspective of Muon Optimizer](https://en.papernotes.org/NeurIPS2026/optimization/move_on_muon_a_hamiltonian_probability_gradient_flow_perspective_of_muon_op/)
- [\[ICLR 2026\] How Muon's Spectral Design Benefits Generalization: A Study on Imbalanced Data](../../ICLR2026/optimization/how_muons_spectral_design_benefits_generalization_a_study_on_imbalanced_data.md)
- [\[NeurIPS 2025\] Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data](../../NeurIPS2025/optimization/implicit_bias_of_spectral_descent_and_muon_on_multiclass_separable_data.md)
- [\[NeurIPS 2026\] From SGD to Muon: Adaptive Optimization via Schatten-p Norms](https://en.papernotes.org/NeurIPS2026/optimization/from_sgd_to_muon_adaptive_optimization_via_schatten_p_norms/)

</div>

<!-- RELATED:END -->
