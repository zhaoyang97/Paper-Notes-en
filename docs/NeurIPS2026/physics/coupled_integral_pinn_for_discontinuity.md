---
title: >-
  [Paper Note] Coupled Integral PINN for Discontinuity
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][physics-informed neural networks] Addressing the optimization barrier where strong-form PINNs exhibit diverging residuals and collapse into overly smooth non-physical states at discontinuities, CI-PINN couples a primitive variable network with an auxiliary integral potential network under entropy and adaptive mask constraints, achieving robust mesh-free shock and rarefaction capturing.
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "physics-informed neural networks"
  - "hyperbolic conservation laws"
  - "discontinuous solutions"
  - "shock capturing"
  - "integral-form relaxation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/coupled_integral_pinn_for_discontinuity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/coupled_integral_pinn_for_discontinuity/) for clean math rendering, diagrams, and cross-venue search.

# Coupled Integral PINN for Discontinuity

**Conference**: NeurIPS 2026  
**arXiv**: [2411.11276](https://arxiv.org/abs/2411.11276)  
**Area**: Physics & Scientific Computing  
**Keywords**: physics-informed neural networks, hyperbolic conservation laws, discontinuous solutions, shock capturing, integral-form relaxation  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/coupled_integral_pinn_for_discontinuity/](https://en.papernotes.org/NeurIPS2026/physics/coupled_integral_pinn_for_discontinuity/)  

## TL;DR
Addressing the optimization barrier where strong-form PINNs exhibit diverging residuals and collapse into overly smooth non-physical states at discontinuities, CI-PINN couples a primitive variable network with an auxiliary integral potential network under entropy and adaptive mask constraints, achieving robust mesh-free shock and rarefaction capturing.

## Background & Motivation
In fluid dynamics, gas dynamics, and multiphase porous-media transport, hyperbolic conservation laws frequently develop steep gradients and jump discontinuities—such as shock waves and contact discontinuities—due to the convergence and intersection of characteristic curves. Standard Physics-Informed Neural Networks (PINNs) minimize the strong differential residuals of governing equations on collocation points via automatic differentiation. However, when applied to forward problems involving discontinuities without interior observational data, strong-form PINNs fail systematically, yielding excessively smeared interfaces or completely non-physical smooth surrogates that satisfy residuals superficially but violate conservation jump conditions.

This failure stems from a fundamental mismatch between the strong-form residual objective and the hyperbolic weak-solution concept. The paper theoretically proves that as a smooth neural approximation sharpens toward a true discontinuous shock of jump amplitude $\|\Delta \mathbf{q}\|$ across a transition layer of thickness $\varepsilon$, spatial gradients scale as $\mathcal{O}(1/\varepsilon)$. Over the shock layer of space-time measure $\mathcal{O}(\varepsilon)$, the strong-form $L_2$ residual strictly diverges at a rate of $\mathcal{O}(1/\varepsilon)$ as $\varepsilon \to 0$. Consequently, the true discontinuous entropy solution is not a local minimum in the strong-form loss landscape; rather, optimization gradients actively repel the network away from sharp interfaces toward diffused artifacts where spatial gradients shrink to near zero.

Inspired by classical finite volume methods (FVM) that enforce integral flux balance across control volumes to admit weak solutions, this work circumvents the derivative singularity barrier entirely in a continuous, mesh-free framework. **Core idea: construct a dual-network Coupled Integral PINN (CI-PINN) that decouples primitive state variables from an auxiliary integral potential network, enforcing PDE conservation in integral potential form alongside an entropy admissibility inequality and an adaptive compressive shock mask.**

## Method

### Overall Architecture
CI-PINN targets $d$-dimensional nonlinear hyperbolic conservation laws $\partial_t \mathbf{q} + \nabla \cdot \mathbf{F}(\mathbf{q}) = \mathbf{0}$ by employing two coordinated fully connected neural networks. The primitive network $\tilde{\mathbf{u}}(x, t)$ predicts the primitive state variables (e.g., density $\rho$, velocity $u$, and pressure $p$), which map deterministically to conserved variables $\tilde{\mathbf{q}} = \mathbf{q}(\tilde{\mathbf{u}})$. The auxiliary potential network $\tilde{\mathbf{S}}(x, t) = \{\tilde{\mathbf{S}}_j(x, t)\}_{j=1}^d$ learns the antiderivative/spatial potential representation of the conserved quantities. Because differentiation is applied to the continuous potential field rather than directly to the discontinuous primitive variables, the loss function remains bounded and smooth even across sharp shocks.

The training framework enforces four joint conditions: initial and boundary condition satisfaction, divergence consistency between the potential and conserved variables, integral-form flux balance, and entropy inequality admissibility. In smooth flow regions, an adaptive compression mask retains strong-form residual guidance for efficient convergence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Spacetime Coordinates (x, t)"] --> DUAL["Dual-Network Decoupling of Primitive and Potential Fields"]
    DUAL --> CPL["Divergence Coupling and Integral Flux Balance"]
    CPL --> ENT["Entropy Admissibility Inequality Constraint"]
    ENT --> MASK["Adaptive Compressive Flow Shock Masking"]
    MASK --> OUT["Accurate Discontinuous & Rarefaction State Output"]
```

### Key Designs

**1. Dual-Network Decoupling of Primitive and Potential Fields: eliminating derivative singularities**
Vanilla PINNs suffer from unbounded gradient blow-up because spatial derivatives are taken directly on discontinuous state fields $\tilde{\mathbf{q}}$. CI-PINN employs two parallel MLPs: the primitive network approximates physical variables $\tilde{\mathbf{u}}$, while the potential network $\tilde{\mathbf{S}}$ represents the spatial integral (antiderivative) of the conserved variables. Since integration increases regularity, a jump discontinuity in $\tilde{\mathbf{q}}$ manifests only as a mild Lipschitz kink in $\tilde{\mathbf{S}}$ across a codimension-one interface of zero measure. Consequently, derivatives of $\tilde{\mathbf{S}}$ remain square-integrable and well-behaved, removing the $\mathcal{O}(1/\varepsilon)$ divergence penalty.

**2. Divergence Coupling and Integral Flux Balance: mesh-free weak-form algebraic closure**
To ensure that the auxiliary potential accurately tracks the physical conservation law without requiring grid meshes or numerical quadrature, CI-PINN imposes two point-wise relations:
$$\nabla \cdot \tilde{\mathbf{S}}(x, t) \approx \tilde{\mathbf{q}}(x, t)$$
$$\partial_t \tilde{\mathbf{S}}_j(x, t) + \mathbf{F}_j(\tilde{\mathbf{q}}(x, t)) \approx \mathbf{0}, \quad j = 1, \dots, d$$
These terms enforce the conservation law in integral relaxation form. Since the required derivatives $\nabla \cdot \tilde{\mathbf{S}}$ and $\partial_t \tilde{\mathbf{S}}$ are evaluated purely through automatic differentiation on mesh-less collocation points, CI-PINN avoids spatial control-volume meshing, cell-edge flux reconstruction, and numerical quadrature errors.

**3. Entropy Admissibility Inequality Constraint: eliminating non-physical weak solutions**
Satisfying the integral Rankine–Hugoniot jump condition alone does not guarantee uniqueness, as hyperbolic conservation laws can admit non-physical expansion shocks. CI-PINN incorporates a mathematical convex entropy function $\eta(\mathbf{q})$ and its corresponding entropy flux vector $\boldsymbol{\phi}(\mathbf{q})$, satisfying the compatibility condition $\nabla_\mathbf{q} \boldsymbol{\phi}^{(i)}(\mathbf{q}) = \nabla_\mathbf{q} \eta(\mathbf{q})^\top \nabla_\mathbf{q} \mathbf{F}^{(i)}(\mathbf{q})$. A one-sided penalty is applied to enforce the thermodynamic entropy inequality:
$$\partial_t \eta(\tilde{\mathbf{q}}) + \nabla \cdot \boldsymbol{\phi}(\tilde{\mathbf{q}}) \le 0$$
This constraint selectively penalizes entropy-violating states while remaining active only when non-physical expansion waves emerge.

**4. Adaptive Compressive Flow Shock Masking: balancing smoothness and shock robustness**
While strong-form residuals break down at discontinuities, they provide an informative and rapidly converging optimization signal in smooth flow zones. CI-PINN balances both objectives by weighting the strong-form residual with an adaptive mask $(1 - w_i)$, where $w_i \in [0, 1]$ detects flow compression via the negative spatial divergence of the velocity field:
$$w_i = \sigma\Big(k\,\mathrm{ReLU}\big(-\nabla_\mathbf{x} \cdot \tilde{\mathbf{v}}(\mathbf{x}_i, t_i)\big)\Big)$$
Here $\tilde{\mathbf{v}}$ is the predicted velocity field, and $k > 0$ controls transition sharpness. When fluid elements compress prior to shock formation, $w_i \to 1$, zeroing out the strong-form loss in discontinuous regions to prevent blow-up, while fully activating it in smooth expansion and advection zones.

### Loss & Training
The overall loss function aggregates five weighted objective terms:
$$\begin{aligned}
L &= \lambda_{\mathrm{ibc}} \frac{1}{N_b}\sum_{j=1}^{N_b} \|\mathbf{u}_{\mathrm{IBC}}(x_j, t_j) - \tilde{\mathbf{u}}(x_j, t_j)\|_2^2 \\
&\quad + \lambda_{\mathrm{phy}} \frac{1}{N_f d}\sum_{i=1}^{N_f}\sum_{k=1}^d \|\partial_t \tilde{\mathbf{S}}_k(x_i, t_i) + \mathbf{F}_k(\tilde{\mathbf{q}}(x_i, t_i))\|_2^2 \\
&\quad + \lambda_{\mathrm{cpl}} \frac{1}{N_f}\sum_{i=1}^{N_f} \|\nabla \cdot \tilde{\mathbf{S}}(x_i, t_i) - \tilde{\mathbf{q}}(x_i, t_i)\|_2^2 \\
&\quad + \lambda_{\mathrm{ent}} \frac{1}{N_f}\sum_{i=1}^{N_f} \Big[\max\big(0, \partial_t \eta(\tilde{\mathbf{q}}) + \nabla \cdot \boldsymbol{\phi}(\tilde{\mathbf{q}})\big)\Big]^2 \\
&\quad + \lambda_{\mathrm{str}} \frac{1}{N_f}\sum_{i=1}^{N_f} (1 - w_i) \|\partial_t \tilde{\mathbf{q}}(x_i, t_i) + \nabla \cdot \mathbf{F}(\tilde{\mathbf{q}}(x_i, t_i))\|_2^2
\end{aligned}$$
Optimization is performed directly on randomly sampled spatio-temporal collocation points using gradient descent, without requiring mesh generation or numerical quadrature.

## Key Experimental Results

### Main Results
On 1D inviscid Burgers' equation, non-convex Buckley–Leverett (BL) problem, and 1D Euler shock tubes (Sod and Lax), CI-PINN is compared against control-volume PINN (cvPINN), integral PINN (IPINN), and advanced strong-form baselines (Modified MLP, Causal Training, RWF, Adaptive lr, Vanilla PINN).

The table below reports error metrics for the inviscid Burgers equation across the Global domain, Shock neighborhood, and Rarefaction region (values scaled by $10^{-3}$):

| Model | Global $L_2$ | Global $L_1$ | Shock $L_2$ | Shock $L_1$ | Rarefaction $L_2$ | Rarefaction $L_1$ |
|---|---|---|---|---|---|---|
| **CI-PINN (Ours)** | **47.04** | **7.55** | **103.67** | **21.26** | 25.47 | 10.95 |
| cvPINN | 96.15 | 18.18 | 211.89 | 62.34 | 60.45 | 19.54 |
| IPINN | 153.23 | 65.39 | 166.24 | 39.80 | 225.02 | 159.59 |
| Modified MLP | 120.62 | 54.59 | 258.13 | 217.81 | 7.40 | 3.62 |
| Causal Training | 282.44 | 109.26 | 561.66 | 325.96 | 112.72 | 99.60 |
| RWF | 131.00 | 58.74 | 280.65 | 232.72 | 37.09 | 5.91 |
| Adaptive lr | 146.20 | 71.94 | 307.54 | 265.51 | 22.34 | 14.89 |
| Vanilla PINN | 123.87 | 56.58 | 266.31 | 222.87 | 18.92 | 7.45 |

### Analysis on Strong Shock Tubes and 2D Flows
In the 1D Euler Lax shock tube problem characterized by a strong shock, a contact discontinuity, and steep gradients, CI-PINN achieves dominant performance over both integral and strong-form baselines (averaged across $\rho, u, p$, values in $10^{-3}$):

| Region / Metric | CI-PINN (Ours) | cvPINN | IPINN | Modified MLP | Causal | Vanilla PINN |
|---|---|---|---|---|---|---|
| Global $L_1$ | **14.83** | 142.00 | 600.61 | 245.62 | 237.60 | 828.75 |
| Global $L_2$ | **55.89** | 283.63 | 789.22 | 389.87 | 404.06 | 934.98 |
| Shock $L_1$ | **42.18** | 282.83 | 646.66 | 497.16 | 451.16 | 938.51 |
| Shock $L_2$ | **111.55** | 492.82 | 1061.01 | 818.64 | 652.92 | 940.05 |
| Rarefaction $L_1$ | **55.74** | 268.49 | 309.37 | 488.70 | 266.65 | 852.34 |
| Rarefaction $L_2$ | **168.17** | 338.42 | 532.36 | 569.93 | 362.03 | 779.72 |

In 2D Shallow-Water Equations (SWE) radial dam-break simulations, CI-PINN achieves a space-time $L_2$ error of $26.10 \times 10^{-3}$ for height $h$, representing an 88.4% error reduction over cvPINN ($225.81 \times 10^{-3}$), and reduces $(u, v)$ velocity $L_2$ errors by 89.4% ($154.01 \to 16.37$ and $152.97 \to 16.25$). For the 2D Euler Riemann problem, CI-PINN decreases pressure $p$ $L_1$ error by 46.0% ($17.66 \to 9.54 \times 10^{-3}$), effectively preventing the wave damping, plateau distortion, and circular asymmetry collapse observed in cvPINN.

### Key Findings
- Integral conservation enforcement is the primary driver for resolving shock discontinuities; strong-form methods consistently suffer shock-region $L_1$ errors exceeding $200 \times 10^{-3}$ due to gradient repulsion.
- cvPINN relies on discrete local control volumes and quadrature, which accumulate numerical dissipation in strong shock and contact regimes, causing severe plateau drift and wave damping; CI-PINN maintains exact plateau levels and wave amplitudes through continuous potential learning.
- The entropy inequality is crucial for suppressing unphysical expansion shocks and oscillations in rarefaction fans, enabling simultaneous sharpness at jumps and smooth fidelity in expansions.

## Highlights & Insights
- Formulates a rigorous optimization-landscape proof showing that strong-form PINN residuals diverge as $\mathcal{O}(1/\varepsilon)$ at sharp interfaces, mathematically explaining why gradient descent actively drives networks toward non-physical smeared profiles.
- Introduces an antiderivative potential formulation that transforms high-order singular spatial differentiation into first-order divergence matching of a continuous Lipschitz potential field.
- Constructs a physically grounded compression mask based on velocity field convergence ($-\nabla_\mathbf{x} \cdot \tilde{\mathbf{v}}$) that smoothly deactivates strong-form penalties in shock zones while accelerating training in smooth zones.

## Limitations & Future Directions
- Balancing five loss terms ($\lambda_{\mathrm{ibc}}, \lambda_{\mathrm{phy}}, \lambda_{\mathrm{cpl}}, \lambda_{\mathrm{ent}}, \lambda_{\mathrm{str}}$) introduces hyperparameter tuning overhead; future work can leverage constrained optimization (such as Augmented Lagrangian methods) to adaptively enforce multipliers.
- The framework is evaluated on forward PDE problems without interior measurements; extending the dual potential formulation to inverse parameter identification and irregular engineering geometries remains an open direction.

## Related Work & Comparison
- **vs Vanilla PINN & Strong-form Enhancements (Causal, Modified MLP, RWF)**: Strong-form approaches penalize pointwise differential residuals, which blow up at shocks and penalize sharp profiles; CI-PINN shifts the governing constraint to an integral potential, removing the divergence barrier.
- **vs cvPINN (Control Volume PINN)**: cvPINN enforces flux conservation across local discrete cells via numerical quadrature, making it sensitive to discretization choices and numerical diffusion; CI-PINN is fully mesh-free and eliminates local quadrature errors.
- **vs Weak-PINNs / Variational PINNs (hp-VPINNs, WPINN)**: Variational formulations depend on test-space design and multidimensional numerical integration; CI-PINN operates via point-wise automatic differentiation of learned potentials, maintaining algorithmic simplicity.

## Score
- Novelty: ⭐⭐⭐⭐⭐ [Provides a rigorous theoretical proof of strong-form divergence at shocks and introduces a novel mesh-free dual potential network architecture]
- Empirical Validation: ⭐⭐⭐⭐⭐ [Extensive evaluations across 1D Burgers, non-convex Buckley-Leverett, Euler shock tubes, and 2D SWE/Euler benchmarks with granular regional metrics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations, precise physical insights, and thorough analytical motivation]
- Impact: ⭐⭐⭐⭐⭐ [Delivers a robust and scalable blueprint for solving hyperbolic conservation laws and discontinuous flows with physics-informed deep learning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] SVD-NO: Learning PDE Solution Operators with SVD Integral Kernels](../../AAAI2026/physics/svd-no_learning_pde_solution_operators_with_svd_integral_kernels.md)
- [\[ICML 2026\] Loss Landscape Diagnosis for Gradient-Based Gray-Scott System Inversion: Disentangling the Roles of PINN Components](../../ICML2026/physics/loss_landscape_diagnosis_for_gradient-based_gray-scott_system_inversion_disentan.md)
- [\[ICLR 2026\] DRIFT-Net: A Spectral--Coupled Neural Operator for PDEs Learning](../../ICLR2026/physics/drift-net_a_spectral--coupled_neural_operator_for_pdes_learning.md)
- [\[ICLR 2026\] Extending Fourier Neural Operators for Modeling Parameterized and Coupled PDEs](../../ICLR2026/physics/extending_fourier_neural_operators_for_modeling_parameterized_and_coupled_pdes.md)
- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)

</div>

<!-- RELATED:END -->
