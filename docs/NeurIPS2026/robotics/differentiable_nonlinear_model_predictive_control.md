---
title: >-
  [Paper Note] Differentiable Nonlinear Model Predictive Control
description: >-
  [NeurIPS 2026][Robotics][Differentiable MPC] This paper presents an efficient framework for computing forward and adjoint solution sensitivities of general nonlinear optimal control problems using the implicit function theorem and interior-point smoothing, featuring a two-solver architecture implemented in acados that outperforms state-of-the-art differentiable solvers by over 3x on CPU.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Differentiable MPC"
  - "Nonlinear Model Predictive Control"
  - "Interior-Point Methods"
  - "Implicit Function Theorem"
  - "Adjoint Sensitivities"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/differentiable_nonlinear_model_predictive_control/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/differentiable_nonlinear_model_predictive_control/) for clean math rendering, diagrams, and cross-venue search.

# Differentiable Nonlinear Model Predictive Control

**Conference**: NeurIPS 2026  
**arXiv**: [2505.01353](https://arxiv.org/abs/2505.01353)  
**Code**: [https://github.com/acados/acados](https://github.com/acados/acados)  
**Area**: Robotics  
**Keywords**: Differentiable MPC, Nonlinear Model Predictive Control, Interior-Point Methods, Implicit Function Theorem, Adjoint Sensitivities  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/differentiable_nonlinear_model_predictive_control/](https://en.papernotes.org/NeurIPS2026/robotics/differentiable_nonlinear_model_predictive_control/)  

## TL;DR
This paper presents an efficient framework for computing forward and adjoint solution sensitivities of general nonlinear optimal control problems using the implicit function theorem and interior-point smoothing, featuring a two-solver architecture implemented in acados that outperforms state-of-the-art differentiable solvers by over 3x on CPU.

## Background & Motivation
Combining deep reinforcement learning and imitation learning with nonlinear model predictive control (NMPC) is a prominent paradigm that unites data-driven adaptability with the safety, robustness, and constraint satisfaction guarantees of control theory. In agile robotics, high-speed autonomous racing, quadrotor swarms, and smart microgrids, embedding an MPC layer with explicit system dynamics and physical state/input limits guarantees that actions do not violate operational bounds. However, when embedding MPC as a differentiable optimization layer within end-to-end neural network policies, backpropagating policy gradients requires efficient, robust parametric solution sensitivities for general nonconvex, constrained optimization programs.

Prior differentiable optimization packages in the machine learning community suffer from critical limitations. OptNet and cvxpylayers are strictly restricted to convex quadratic or cone programming and cannot handle nonlinear dynamics or nonlinear inequalities. Theseus tackles nonlinear least squares but relies on soft penalty formulations rather than hard physical constraints. Meanwhile, pioneering differentiable MPC frameworks such as mpc.pytorch are restricted to simple box bounds on controls and reuse the convex Gauss-Newton Hessian approximation when differentiating through KKT conditions. As discovered in optimal control theory and verified in this work, substituting an approximate Hessian for the exact Lagrangian Hessian in implicit differentiation leads to severely distorted, incorrect gradients. Furthermore, across active-set transitions where constraints activate or deactivate, the solution mapping is inherently nonsmooth, causing the classical implicit function theorem (IFT) to encounter undefined derivatives and resulting in gradient explosions or convergence failure.

This work bridges the gap between structured numerical optimization and modern automatic differentiation. **The core idea is to employ interior-point logarithmic barrier smoothing to eliminate active-set non-differentiability, prove the equivalence of NLP sensitivities with exact Hessian QP sensitivities, and decouple nominal trajectory optimization from sensitivity backsolving via a dedicated two-solver architecture in acados.**

## Method

### Overall Architecture
For a parametric optimal control problem (OCP) with horizon $N$, state $x$, and control $u$, the system minimizes a parametric cost subject to discrete dynamics and nonlinear constraints given parameters $\theta$. The pipeline consists of five stages: first, a nominal solver converges to a primal-dual solution for a smoothed KKT system; second, the sensitivity solver constructs the exact Lagrangian Hessian and residual derivatives; third, it performs an efficient Riccati factorization on the reduced KKT system; fourth, it projects seeds along forward or adjoint directions; and finally, it delivers exact parameter gradients for downstream policy updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input parameters θ and initial state x0"] --> B["Nominal SQP-IPM solve<br/>converges to primal-dual solution"]
    B --> C["Exact Hessian projection<br/>constructs true Lagrangian curvature and J"]
    C --> D["Structured Riccati factorization<br/>eliminates slacks and duals on reduced matrix"]
    E{"Sensitivity evaluation mode"}
    D --> E
    E -->|Forward mode| F["Forward Jacobian backsolve<br/>solves full sensitivity matrix"]
    E -->|Adjoint mode| G["Adjoint sensitivity backsolve<br/>takes seed vector ν and returns s_adj"]
    F --> H["Downstream policy / gradient update"]
    G --> H
```

### Key Designs

**1. Interior-point barrier smoothing: resolving active-set nonsmoothness**
In constrained optimal control, transitioning between active and inactive constraints renders the solution mapping non-differentiable (as in $\min_x (x-\theta^2)^2 \text{ s.t. } -1 \le x \le 1$, where $\partial_\theta x^\star$ is undefined at $\theta = \pm 1$). To overcome this singularity, the method targets a smoothed KKT system using an interior-point target barrier parameter $\tau_{\min} > 0$, replacing strict complementarity $\mu_i h_i(z; \theta) = 0$ with a smooth hyperbolic relation:
$$\mu_i s_i = \tau_{\min}, \quad s_i = -h_i(z; \theta), \quad i=1, \dots, n_h$$
This establishes a differentiable approximation $z_{\mathrm{ipm}}^{\mathrm{sol}}(\tau_{\min}, \theta)$. Theorem 3 proves that as $\tau_{\min} \to 0^+$, the smoothed solution converges to the true optimizer at rate $\mathcal{O}(\tau_{\min})$. Crucially, even when strict complementarity is violated in the original problem, the smoothed solution map remains locally unique and continuously differentiable, providing smooth gradients across active-set switches.

**2. Exact Hessian sensitivity equivalence: eliminating Gauss-Newton distortion**
Real-time SQP algorithms routinely adopt Gauss-Newton Hessian approximations to ensure positive definiteness and fast nominal convergence. Prior differentiable MPC implementations directly reused this approximate Hessian during IFT sensitivity derivation. Theorem 2 formally establishes that the sensitivities of the QP subproblem match those of the original NLP if and only if the exact Lagrangian Hessian $Q_\star = \nabla^2_{zz} \mathcal{L}(z^\star, \lambda^\star, \mu^\star; \bar{\theta})$ is employed at convergence. When nonlinear dynamics or constraints are present, omitting constraint curvatures produces sensitivities that deviate arbitrarily from true finite differences, corrupting policy training.

**3. Two-solver architecture: decoupling nominal efficiency from derivative accuracy**
Nominal optimization and derivative computation impose conflicting requirements: nominal solving benefits from Levenberg-Marquardt regularization, Gauss-Newton approximations, line-search damping, and condensing; in contrast, sensitivity analysis demands the unregularized exact Lagrangian Hessian and a precise target $\tau_{\min}$. To resolve this tension, the authors propose a two-solver architecture: the nominal solver uses any desired QP solver or regularization to find the primal-dual solution $w^\star(\bar{\theta})$, which is passed to a sensitivity solver that constructs the exact Hessian, performs a single Riccati factorization, and executes the sensitivity backsolve.

**4. Adjoint sensitivities with structured Riccati factorization**
For end-to-end learning where a scalar objective is backpropagated, computing full forward Jacobians over high-dimensional parameters $n_\theta \gg n_w$ is computationally wasteful. Given an adjoint seed $\nu \in \mathbb{R}^{n_w}$, the adjoint sensitivity is given by:
$$s_{\mathrm{adj}} = J_\star(w^\star; \tau, \theta)^\top (\mathcal{M}_\star(w^\star; \tau, \theta)^{-\top} \nu)$$
Although the KKT coefficient matrix $\mathcal{M}_\star$ is unsymmetric, eliminating slacks $\Delta s$ and duals $\Delta \mu$ recovers a symmetric block-tridiagonal reduced matrix $\widetilde{\mathcal{M}}_\star$. Implemented in HPIPM and BLASFEO, a specialized right-hand-side reduction enables classical Riccati factorization of complexity $\mathcal{O}(N(n_x+n_u)^3)$ and backsolves of complexity $\mathcal{O}(N(n_x+n_u)^2)$, evaluating an adjoint gradient 2.5x faster than full forward sensitivities.

### Loss & Training
When embedded within reinforcement learning (e.g. Actor-Critic MPC) or imitation learning pipelines (e.g. leap-c / PyTorch), the differentiable MPC layer receives predicted weights, target setpoints, or dynamics parameters from an upper-level policy network. The task loss gradient $\nabla_{u_0} \mathcal{L}_{\mathrm{task}}$ enters the sensitivity solver as seed $\nu$, producing $\nabla_\theta \mathcal{L}_{\mathrm{task}}$ in a single backward pass. Adjusting $\tau_{\min} \in [10^{-8}, 10^{-2}]$ balances optimization accuracy with gradient smoothing.

## Key Experimental Results

### Main Results
Benchmark execution timings on an Intel Core i7-8665U CPU solving $n_{\mathrm{batch}}=128$ bounded LQR instances ($N=20, n_x=8, n_u=4, n_\theta=248$) under different control bounds $u_{\max}$ comparing acados with mpc.pytorch and cvxpygen (OSQP):

| Control Bound $u_{\max}$ | Stage | acados (Ours) | mpc.pytorch | cvxpygen (OSQP) | Speedup (vs mpc / cvx) |
|---|---|---|---|---|---|
| $10^4$ (unconstrained) | Nominal solution | **8.5 ms** | 78 ms | 262 ms | **9.2× / 31×** |
| $10^4$ (unconstrained) | Solution + adjoint sens. | **34.5 ms** | 125 ms | 658 ms | **3.6× / 19×** |
| $1.0$ (constrained) | Nominal solution | **17.6 ms** | 21024 ms | 6402 ms | **1200× / 360×** |
| $1.0$ (constrained) | Solution + adjoint sens. | **42.0 ms** | 21899 ms | 6845 ms | **520× / 160×** |

On a high-end desktop (Nvidia RTX 3080 Ti GPU and AMD Ryzen 9 5950X CPU), GPU-accelerated mpc.pytorch required 14.64 s for solving and differentiating the constrained case ($u_{\max}=1.0$), whereas CPU-based acados completed in 0.033 s (a 450x speedup), illustrating that small-scale OCP batching fails to exploit GPU parallelism while suffering from iLQR active-set oscillations.

### Ablation Study: Sensitivity Formulation & Hessian Accuracy
Timing and gradient accuracy analysis on a nonlinear mass-chain system ($N=40, n_x=9, n_u=3, n_\theta=113$):

| Configuration / Mode | Time per eval | Relative Speedup | Gradient Accuracy vs FD | Note |
|---|---|---|---|---|
| Full Forward Jacobian | ~1.30 ms | 1.0× (Baseline) | Exact match | Computes derivatives along all $n_\theta$ directions |
| Adjoint (1 seed) | **~0.52 ms** | **2.5×** | Exact match | Standard mode for scalar backpropagation |
| Adjoint (10 seeds) | ~0.75 ms | 1.7× | Exact match | Cost grows as multiple $J^\top$ matrix products accumulate |
| Gauss-Newton IFT (Approx H) | ~0.52 ms | 2.5× | **Severely incorrect** | Omits nonlinear dynamics curvature; gradient wrong |

### Key Findings
- In the tightly bounded setting ($u_{\max}=1.0$, where ~7.3% of constraints are active), active-set heuristics in mpc.pytorch failed to converge consistently due to inability to drop constraints from the active set guess, whereas interior-point methods in acados exhibited deterministic convergence and up to 1200x speedups.
- On high-dimensional parameter problems, evaluating a single adjoint sensitivity is approximately 2.5x faster than forward sensitivity evaluation, confirming its efficiency for backpropagation.
- Relying on a Gauss-Newton Hessian approximation within the IFT yields sensitivities that completely disagree with finite differences, demonstrating that exact Lagrangian Hessians are indispensable for nonlinear optimal control.

## Highlights & Insights
- **Decoupled Two-Solver Paradigm**: Separates nominal trajectory optimization from sensitivity evaluation, allowing unconstrained use of heuristics during nominal solves while strictly preserving exact Lagrangian curvatures during differentiation.
- **Log-Barrier Parameter as a Gradient Regularizer**: Highlights how the interior-point barrier parameter $\tau_{\min}$ can act as a tunable smoothing factor in reinforcement learning, mitigating gradient discontinuities near constraint boundaries.
- **Exploiting OCP Sparsity via Riccati Recursion**: By embedding adjoint right-hand-side reductions into HPIPM, the sensitivity computation scales strictly linearly with horizon length $N$, avoiding cubic dense factorization costs.

## Limitations & Future Work
- **CPU Bound**: Currently restricted to multi-core CPU architectures via OpenMP; native GPU tensor kernel acceleration is not yet supported in acados.
- **Discrete Dynamics Requirement**: System dynamics must be provided in discrete explicit algebraic form; embedded continuous Runge-Kutta integrators with sensitivity propagation do not yet support general parametric differentiation.
- **Outlook**: Future research includes extending the formulation to conservative Jacobians and integrating continuous DAE integrators directly into the sensitivity solver.

## Related Work & Insights
- **vs mpc.pytorch (Amos et al., 2018)**: mpc.pytorch is restricted to box-bounded affine systems with quadratic costs and uses approximate Gauss-Newton Hessians; this work supports general nonlinear dynamics and constraints with exact Hessians and barrier smoothing, achieving 3x to 1000x speedups.
- **vs cvxpygen / cvxpylayers (Agrawal et al., 2019 / Schaller et al., 2025)**: cvxpy derivatives are strictly limited to convex optimization and do not exploit the temporal chain structure of OCPs via Riccati factorization.
- **vs Theseus (Pineda et al., 2022)**: Theseus is tailored to unconstrained or soft-constrained nonlinear least squares; this work handles hard nonlinear constraints with interior-point smoothing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation uniting interior-point smoothing, exact Lagrangian Hessians, and OCP structure.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks against SOTA baselines across CPUs and GPUs, with thorough finite-difference verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition with precise theorems, assumptions, and failure mode analyses.
- Value: ⭐⭐⭐⭐⭐ Open-source contribution in acados and leap-c establishing a robust foundational building block for safe learning-based control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] A latent control model for realistic rodent motion](https://en.papernotes.org/NeurIPS2026/robotics/a_latent_control_model_for_realistic_rodent_motion/)
- [\[ICLR 2026\] Differentiable Simulation of Hard Contacts with Soft Gradients for Learning and Control](../../ICLR2026/robotics/differentiable_simulation_of_hard_contacts_with_soft_gradients_for_learning_and_.md)
- [\[ICLR 2026\] Efficient Differentiable Contact Model with Long-range Influence](../../ICLR2026/robotics/efficient_differentiable_contact_model_with_long-range_influence.md)
- [\[NeurIPS 2026\] Differentiable Learning of Lifted Action Schemas for Classical Planning](https://en.papernotes.org/NeurIPS2026/robotics/differentiable_learning_of_lifted_action_schemas_for_classical_planning/)
- [\[NeurIPS 2026\] ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection](https://en.papernotes.org/NeurIPS2026/robotics/ati-vla_action-centric_predictive_visionlanguageaction_models_via_actionable_ali/)

</div>

<!-- RELATED:END -->
