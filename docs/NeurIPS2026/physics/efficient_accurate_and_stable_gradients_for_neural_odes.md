---
title: >-
  [Paper Note] Efficient, Accurate and Stable Gradients for Neural ODEs
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Neural ODEs] Introduces a general class of algebraically reversible single-step ODE solvers that achieve exact gradients, high-order convergence, and non-zero linear stability, training Neural ODEs in $\mathcal{O}(n)$ time and $\mathcal{O}(1)$ memory to strictly outperform recursive checkpointing.
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "Neural ODEs"
  - "algebraically reversible solvers"
  - "backpropagation"
  - "adjoint sensitivity"
  - "numerical stability"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/) for clean math rendering, diagrams, and cross-venue search.

# Efficient, Accurate and Stable Gradients for Neural ODEs

**Conference**: NeurIPS 2026  
**arXiv**: [2410.11648](https://arxiv.org/abs/2410.11648)  
**Code**: [https://github.com/sammccallum/reversible-solvers](https://github.com/sammccallum/reversible-solvers)  
**Area**: Physics & Scientific Computing  
**Keywords**: Neural ODEs, algebraically reversible solvers, backpropagation, adjoint sensitivity, numerical stability  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/](https://en.papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/)  

## TL;DR
Introduces a general class of algebraically reversible single-step ODE solvers that achieve exact gradients, high-order convergence, and non-zero linear stability, training Neural ODEs in $\mathcal{O}(n)$ time and $\mathcal{O}(1)$ memory to strictly outperform recursive checkpointing.

## Background & Motivation
Neural Ordinary Differential Equations (Neural ODEs) parameterize the vector field of an ODE using a neural network, offering powerful inductive biases for scientific modeling (such as Hamiltonian and Lagrangian networks or universal differential equations) and irregularly sampled continuous time-series. Training Neural ODEs requires backpropagating through the numerical ODE integration process, which traditionally presents an acute trade-off between runtime and memory footprint. Standard approaches fall into two main categories: the continuous adjoint state method (optimize-then-discretize), which achieves $\mathcal{O}(1)$ memory complexity but only computes approximate gradients due to numerical solver truncation discrepancies between forward and reverse integration passes; and direct automatic differentiation through the discrete numerical solver operations (discretize-then-optimize), which produces strictly exact gradients but incurs an $\mathcal{O}(n)$ memory cost that rapidly exhausts GPU memory for long simulation horizons.

To maintain exact discrete gradients while curbing memory usage, the prevailing state-of-the-art relies on recursive checkpointing schemes. Online recursive checkpointing strategically trades off recomputation against storage, guaranteeing $\mathcal{O}(n \log n)$ time complexity while caching $\mathcal{O}(\sqrt{n})$ checkpoint states along the integration path. However, in scientific computing problems requiring thousands of solver steps or under stiff dynamics with adaptive step-size control, this repeated forward recomputation introduces massive runtime overhead—often rendering training tens or hundreds of times slower than an ideal linear-time pass.

While algebraically reversible solvers (such as the Asynchronous Leapfrog integrator ALF or reversible Heun) were previously proposed to dynamically reconstruct forward states in closed form—achieving theoretical $\mathcal{O}(n)$ runtime and $\mathcal{O}(1)$ memory without storing intermediate activations—they suffer from two fatal limitations: they are strictly limited to low-order convergence (second-order), and they are nowhere linearly stable on standard scalar test equations, causing severe numerical divergence and gradient explosion in practical applications. **Core idea: formulate a symmetric coupling architecture for single-step numerical solvers with a tunable coupling parameter $\lambda$, enabling any high-order Runge-Kutta solver to become algebraically reversible while inheriting its high-order convergence order and establishing a provably non-zero linear numerical stability region.**

## Method

### Overall Architecture
The core philosophy is to transform any single-step numerical ODE solver into an augmented, algebraically reversible dynamical system over state pairs $\{y_n, z_n\}$. For an autonomous or non-autonomous system $\frac{\mathrm{d}y}{\mathrm{d}t} = f_\theta(t, y)$, an auxiliary variable $z$ is initialized to $z_0 = y_0 = y(0)$. During the forward solve, the system alternates between the forward and backward numerical step operators of a base solver $\Psi$. During backpropagation from terminal scalar loss $\mathcal{L}(y_N)$, rather than fetching cached forward states from memory or recomputing trajectories from distant checkpoints, the backward solve executes exact closed-form algebraic inversions step-by-step from $t_{n+1}$ down to $t_n$. Simultaneously, reverse-mode automatic differentiation computes the vector-Jacobian products (VJPs) across the reconstructed local graph.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Initial Condition y_0, z_0 = y(0)"] --> Fwd["Symmetric Coupled Forward Step<br/>y_{n+1}=λy_n+(1-λ)z_n+Ψ_h(t_n,z_n)<br/>z_{n+1}=z_n-Ψ_{-h}(t_{n+1},y_{n+1})"]
    Fwd --> Term["Terminal State y_N, z_N<br/>Evaluate Loss L(y_N)"]
    Term --> RevState["Closed-Form Algebraic Reconstruction<br/>z_n=z_{n+1}+Ψ_{-h}(t_{n+1},y_{n+1})<br/>y_n recovered via closed inversion"]
    RevState --> VJP["Local Adjoint Vector-Jacobian Products<br/>Evaluate ∂Ψ/∂y, ∂Ψ/∂z, ∂Ψ/∂θ for exact gradients"]
    VJP --> Out["Accumulated Exact Gradients θ̄ with O(1) Memory"]
```

### Key Designs

**1. Symmetric coupled algebraically reversible formulation: closed-form reversibility with arbitrary high-order convergence**

Conventional discrete integration is irreversible due to numerical dissipation, while previous reversible deep learning architectures were restricted to fixed second-order leapfrog schemes. To generalize arbitrary high-order numerical solvers (e.g., RK4, Ralston3, or Midpoint) into reversible forms, the method establishes an augmented state progression $\{y_n, z_n\}_{n \ge 0}$ with initial state $y_0 = z_0 = y(0)$ defined by:
$$y_{n+1} = \lambda y_n + (1 - \lambda) z_n + \Psi_h(t_n, z_n)$$
$$z_{n+1} = z_n - \Psi_{-h}(t_{n+1}, y_{n+1})$$
where $\Psi_h$ is a single-step numerical ODE solver with step size $h$, and $\lambda \in (0, 1]$ represents a scalar coupling parameter. Because $z_{n+1}$ is updated purely from $z_n$ and the newly computed $y_{n+1}$, this scheme is algebraically reversible in closed form:
$$z_n = z_{n+1} + \Psi_{-h}(t_{n+1}, y_{n+1})$$
$$y_n = \lambda^{-1} y_{n+1} + (1 - \lambda^{-1}) z_n - \lambda^{-1} \Psi_h(t_n, z_n)$$
Assuming the base solver $\Psi$ satisfies standard Lipschitz continuity and achieves order-$k$ local accuracy, Theorem 2.1 proves that the global discretization error satisfies $\|y_n - y(t_n)\| \le C h^k$. Thus, the reversible solver directly inherits the high-order convergence rate of the underlying integrator $\Psi$, breaking through the historical second-order limitation of reversible ODE methods.

**2. Parameter $\lambda$-controlled linear stability: overcoming nowhere-stable numerical behavior**

Prior reversible integrators such as ALF and reversible Heun are completely unstable on the standard linear test equation $\frac{\mathrm{d}y}{\mathrm{d}t} = \alpha y$ ($\alpha < 0$), with spectral radii strictly exceeding unity for any positive step size $h$. In this work, the coupling coefficient $\lambda$ serves as a critical mechanism to tame numerical stability. Utilizing the Runge-Kutta transfer function representation $\Psi_h(t_n, y_n) = R(h\alpha) y_n$, the coupled system is cast into matrix form. By mapping the characteristic polynomial into the open unit disc via bilinear transformation and the Routh-Hurwitz criterion, Theorem 2.3 establishes the necessary and sufficient condition for linear stability:
$$|\Gamma| < 1 + \lambda, \quad \text{where } \Gamma = 1 + \lambda - (1 - \lambda) R(-h\alpha) - R(-h\alpha) R(h\alpha)$$
For instance, with an explicit Euler base solver ($R(h\alpha) = h\alpha$), this condition simplifies to $h\alpha > \lambda - 1$. As $\lambda \to 0$, the system recovers half of the linear stability region of forward Euler. However, because backward reconstruction contains $\lambda^{-1}$ terms, decreasing $\lambda$ excessively degrades reverse-step numerical stability. Balancing both forward and backward stability demands keeping $\lambda$ close to 1, with $\lambda \in [0.99, 0.999]$ empirically providing robust stability and ensuring a genuine non-zero stability region.

**3. Dynamic recomputation adjoint backpropagation: exact gradients in $\mathcal{O}(n)$ time and $\mathcal{O}(1)$ memory**

Given a scalar loss $\mathcal{L}(y_N)$ on the terminal state, backpropagation requires zero cached intermediate solver operations. Beginning at $t_N$, each reverse step reconstructs $(t_n, y_n, z_n)$ algebraically, followed by backward automatic differentiation through the forward step's computation graph using vector-Jacobian products:
$$\bar{y}_{n+1} \leftarrow \bar{y}_{n+1} - \bar{z}_{n+1} \frac{\partial \Psi_{-h}(t_{n+1}, y_{n+1})}{\partial y_{n+1}}, \quad \bar{y}_n = \lambda \bar{y}_{n+1}$$
$$\bar{z}_n = \bar{z}_{n+1} + (1 - \lambda) \bar{y}_{n+1} + \bar{y}_{n+1} \frac{\partial \Psi_h(t_n, z_n)}{\partial z_n}$$
$$\bar{\theta} \leftarrow \bar{\theta} - \bar{z}_{n+1} \frac{\partial \Psi_{-h}(t_{n+1}, y_{n+1})}{\partial \theta} + \bar{y}_{n+1} \frac{\partial \Psi_h(t_n, z_n)}{\partial \theta}$$
Memory usage is bounded by storing only the terminal augmented state $\{y_N, z_N\}$ (equivalent to 2 checkpoints), while time complexity remains strictly linear $\mathcal{O}(n)$, eliminating the repetitive $\mathcal{O}(n \log n)$ recalculations required by recursive checkpointing.

**4. Embedded local error inheritance: seamless integration with adaptive step sizes**

For chaotic systems and stiff trajectories where uniform step sizes fail, the reversible solver natively supports adaptive time-stepping. Because the forward update explicitly calls the base step $\Psi_h$, the reversible solver can inherit the local error estimates produced by embedded Runge-Kutta pairs (such as Bogacki-Shampine 3/2, Bosh3). Paired with an adaptive PID controller, the solver dynamically varies step size $h$ while logging accepted step transitions, allowing exact closed-form reversal during backpropagation.

### Loss & Training
All experimental Neural ODE models are parameterized by a two-layer multi-layer perceptron with hidden dimension 10 and $\tanh$ activations. The vector fields are optimized via mean squared error (MSE):
$$\mathcal{L}(\theta) = \frac{1}{M} \sum_{i=1}^M \|y_N^{(i)} - y_{\text{true}}^{(i)}\|_2^2$$
Optimization is conducted using AdamW with an initial learning rate of $10^{-2}$. Applying weight decay ($10^{-5}$) to the network parameters helps constrain the Lipschitz constant of the vector field, significantly bolstering the numerical stability of both reversible solvers and recursive checkpointing across long trajectories. The reversible solver coupling parameter is fixed at $\lambda = 0.99$.

## Key Experimental Results

### Main Results
The method was evaluated across three distinct scientific dynamic discovery tasks: the simulated Chandrasekhar White Dwarf equation, a real-world coupled oscillator system, and a real-world chaotic double pendulum. The baseline is the online recursive checkpointing algorithm with checkpoint counts $c \in [2, 44]$ (where $c \sim \sqrt{n}$ represents the optimal runtime/memory trade-off).

Table 1 presents memory footprint and runtime on the Chandrasekhar White Dwarf equation across various base numerical solvers (mean $\pm$ standard deviation across 3 repeats):

| Method | Memory (Checkpoints) | Euler Runtime (min) | Midpoint Runtime (min) | Ralston3 Runtime (min) | RK4 Runtime (min) |
|---|---|---|---|---|---|
| **Reversible (Ours)** | **2** | **1.5 ± 0.3** | **1.7 ± 0.4** | **1.8 ± 0.2** | **2.2 ± 0.3** |
| Recursive ($c=2$) | 2 | 264.0 ± 17.5 | 280.0 ± 13.7 | 259.9 ± 22.9 | 254.3 ± 16.1 |
| Recursive ($c=4$) | 4 | 30.5 ± 2.3 | 30.3 ± 1.6 | 29.8 ± 2.2 | 29.2 ± 1.8 |
| Recursive ($c=8$) | 8 | 10.7 ± 1.4 | 10.6 ± 1.1 | 10.0 ± 0.4 | 9.9 ± 0.3 |
| Recursive ($c=16$) | 16 | 8.9 ± 1.2 | 9.6 ± 0.6 | 8.4 ± 0.2 | 8.2 ± 0.2 |
| Recursive ($c=32$) | 32 | 8.1 ± 0.8 | 8.7 ± 0.7 | 7.6 ± 0.2 | 7.5 ± 0.2 |
| Recursive ($c=44$) | 44 | 5.2 ± 0.7 | 5.5 ± 0.8 | 4.90 ± 0.04 | 4.95 ± 0.02 |

Both methods converge to an identical final training loss ($0.9 \times 10^{-4}$), demonstrating exact gradient equivalence. For the same memory footprint (2 checkpoints), the reversible solver is over **100× faster** than recursive checkpointing. Even against the optimal recursive checkpointing configuration ($c=44$), the proposed solver delivers a **2.5× speedup** while reducing memory consumption by **22×**.

### Ablation Study
Tables 2 and 3 evaluate convergence accuracy, execution time, and adaptive step-size behavior on physical dynamical benchmarks:

Table 2: Real coupled oscillator benchmark (500 steps, mean $\pm$ standard deviation over 3 repeats)

| Method | Memory (Checkpoints) | Midpoint Runtime (min) | Ralston3 Runtime (min) | RK4 Runtime (min) | Midpoint Loss ($\times 10^{-3}$) | Ralston3 Loss ($\times 10^{-3}$) | RK4 Loss ($\times 10^{-3}$) |
|---|---|---|---|---|---|---|---|
| **Reversible (Ours)** | **2** | **14.3 ± 3.1** | **13.2 ± 0.3** | **19.7 ± 6.6** | **1.0 ± 0.2** | 1.3 ± 0.3 | **1.2 ± 0.4** |
| Recursive ($c=2$) | 2 | 632.2 ± 20.0 | 645.2 ± 7.2 | 654.9 ± 0.8 | 1.0 ± 0.2 | **1.2 ± 0.1** | 1.4 ± 0.3 |
| Recursive ($c=4$) | 4 | 99.0 ± 10.7 | 95.7 ± 1.9 | 97.5 ± 0.1 | - | - | - |
| Recursive ($c=8$) | 8 | 63.4 ± 9.8 | 57.5 ± 1.7 | 58.1 ± 0.2 | - | - | - |
| Recursive ($c=16$) | 16 | 53.8 ± 8.8 | 48.7 ± 2.8 | 48.6 ± 0.1 | - | - | - |
| Recursive ($c=31$) | 31 | 36.6 ± 7.9 | 30.8 ± 2.6 | 30.8 ± 0.1 | - | - | - |

Table 3: Chaotic double pendulum using adaptive Bosh3 solver (PID controller tolerance $10^{-6}$, 5 repeats)

| Method | Memory (Checkpoints) | Runtime (min) | Final Loss ($\times 10^{-3}$) | Adaptive Steps (Mean) |
|---|---|---|---|---|
| **Reversible (Ours)** | **2** | **21.9 ± 2.1** | 8.3 ± 3.2 | 445 ± 14 |
| Recursive ($c=2$) | 2 | 818.2 ± 21.5 | 9.5 ± 2.0 | 422 ± 7 |
| Recursive ($c=4$) | 4 | 135.2 ± 7.1 | 8.6 ± 1.9 | 417 ± 7 |
| Recursive ($c=8$) | 8 | 82.8 ± 1.2 | 12.8 ± 7.4 | 434 ± 14 |
| Recursive ($c=16$) | 16 | 70.8 ± 3.7 | **7.8 ± 1.3** | 432 ± 11 |
| Recursive ($c=32$) | 32 | 62.4 ± 2.7 | 7.9 ± 1.6 | 429 ± 10 |

### Key Findings
- **Zero gradient discrepancy**: Across all tasks, the final loss matches recursive checkpointing, confirming that dynamic algebraic inversion avoids truncation degradation while providing exact discrete gradients.
- **Robust adaptive time-stepping on chaos**: In the chaotic double pendulum experiment, the reversible adaptive integrator averaged 445 steps compared to 417–434 steps for recursive checkpointing, verifying that the improved numerical stability prevents excessive step rejection even in chaotic regimes.

## Highlights & Insights
- Tunable coupling parameter $\lambda$: Unlocks closed-form algebraic reversibility for any single-step numerical solver while resolving the pervasive numerical instability that rendered prior reversible solvers impractical.
- Provable analytical stability: Derives the exact Routh-Hurwitz stability criterion, proving the existence of a non-zero linear stability region for any explicit Runge-Kutta base solver.
- Extensible mathematical blueprint: The symmetric coupled formulation naturally generalizes beyond ODEs to stochastic differential equations (SDEs, e.g., Euler-Heun under Stratonovich calculus), controlled differential equations (CDEs), and spatially semi-discretized partial differential equations (PDEs).

## Limitations & Future Work
- Double forward step evaluations: Forward integration requires updating both $y$ and $z$, doubling vector field evaluations per forward step relative to the base integrator; this cost is only amortized when backpropagation constitutes the computational bottleneck.
- Stability boundary narrower than native solvers: While strictly improving on previous nowhere-stable reversible architectures, the linear stability domain remains smaller than that of the uncoupled base integrator (e.g., approximately half of forward Euler), requiring careful step-size tuning on highly stiff systems.
- Natural next steps include integrating this solver into mainstream libraries such as Diffrax, extending it to implicit deep equilibrium models (DEQs), and benchmarking on large-scale semi-discretized PDEs.

## Related Work & Insights
- **vs Continuous Adjoint Method (Chen et al., 2018)**: Continuous adjoints approximate the backward pass by solving a continuous reverse ODE, suffering from numerical drift on complex trajectories; this work computes exact discrete gradients via automatic differentiation on algebraically inverted states.
- **vs Recursive Checkpointing (Stumm & Walther, 2010)**: Recursive checkpointing requires $\mathcal{O}(\sqrt{n})$ storage and $\mathcal{O}(n \log n)$ time due to repeated forward replays; this work reduces memory to $\mathcal{O}(1)$ and runtime to $\mathcal{O}(n)$.
- **vs Prior Reversible Solvers (ALF, Zhuang et al., 2021; Reversible Heun, Kidger et al., 2021b)**: Earlier reversible methods were locked into second-order formulas and were nowhere linearly stable; this framework supports arbitrary high-order Runge-Kutta integrators with provably non-zero stability regions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first general high-order, algebraically reversible ODE framework with provably non-zero linear stability.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorously evaluated across simulated astrophysical ODEs, real coupled oscillators, and chaotic double pendulum dynamics with adaptive step sizing.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, transparent stability analysis, and well-structured algorithmic presentations.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, memory-efficient optimization engine for scientific machine learning and continuous-depth neural networks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ZNO: Stable Rational Neural Operators in the Z-Domain for Discrete-Time Dynamics](https://en.papernotes.org/NeurIPS2026/physics/zno_stable_rational_neural_operators_in_the_z-domain_for_discrete-time_dynamics/)
- [\[CVPR 2025\] Accurate Differential Operators for Hybrid Neural Fields](../../CVPR2025/physics/accurate_differential_operators_for_hybrid_neural_fields.md)
- [\[NeurIPS 2026\] Geometry Meets Physics: Data-Efficient Pre-Training for Unstructured Neural PDE Solvers](https://en.papernotes.org/NeurIPS2026/physics/geometry_meets_physics_data_efficient_pre_training_for_unstructured_neural_pde_s/)
- [\[AAAI 2026\] PhysicsCorrect: A Training-Free Approach for Stable Neural PDE Simulations](../../AAAI2026/physics/physicscorrect_a_training-free_approach_for_stable_neural_pde_simulations.md)
- [\[NeurIPS 2026\] Efficient Neural Field Learning via Adaptive Coverage and Focused Sampling](https://en.papernotes.org/NeurIPS2026/physics/efficient_neural_field_learning_via_adaptive_coverage_and_focused_sampli/)

</div>

<!-- RELATED:END -->
