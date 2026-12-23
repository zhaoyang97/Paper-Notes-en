---
title: >-
  [Paper Note] Differentiate the Solver, Not the Equation: Reverse-Sweep Adjoints for Block Implicit Simulation
description: >-
  [ICLR 2027][Physics & Scientific Computing][Differentiable Simulation] Solver-level reverse-sweep discrete adjoints for block-coordinate implicit simulators achieve machine-precision gradients at finite depth with 33x speedup, 71x less memory, and 10^6 contact-coupled soft bodies on one GPU.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Differentiable Simulation
  - Block Implicit Solver
  - Adjoint Method
  - Vertex Block Descent
date: 2026-12-19
content_hash: 05ca66a4ea622dec
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli/) for clean math rendering, diagrams, and cross-venue search.

# Differentiate the Solver, Not the Equation: Reverse-Sweep Adjoints for Block Implicit Simulation

**Conference**: ICLR 2027  
**arXiv**: [2608.08559](https://arxiv.org/abs/2608.08559)  
**OpenReview**: [https://openreview.net/forum?id=QSQXQsIZLO](https://openreview.net/forum?id=QSQXQsIZLO)  
**Area**: Physics & Scientific Computing  
**Keywords**: Differentiable Simulation, Block Implicit Solver, Adjoint Method, Vertex Block Descent, Elastodynamics  
**Web**: [https://en.papernotes.org/ICLR2027/physics/differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli/](https://en.papernotes.org/ICLR2027/physics/differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli/)  

## TL;DR
This paper introduces solver-level differentiation for block-coordinate implicit simulators, replacing global adjoint systems and unrolled autodiff with reverse-ordered local $3\times 3$ adjoint sweeps that match autodiff to machine precision at any solver depth, run $33\times$ faster with $71\times$ less memory than unrolled AD, and scale differentiable contact-coupled elastodynamics to $10^6$ soft bodies (~8M vertices) on a single GPU.

## Background & Motivation
Implicit time integrators underpin stiff physical simulation by solving a nonlinear incremental-potential stationarity problem $\nabla G(\bm{x})=\bm{0}$ at every step. Making these solvers differentiable for system identification, trajectory optimization, and closed-loop control has historically forced a trade-off between two strategies. Unrolled automatic differentiation (AD), as in DiffTaichi or gradSim, records every elementary operation of the forward program; it yields exact gradients of what actually ran, but its tape grows with solver depth, rollout length, and mesh resolution, quickly hitting GPU memory limits. Equation-level implicit differentiation, used by DiffPD, DiffCloth, DiffQN, and DiffIPC, bypasses the forward trace via the implicit function theorem by assuming convergence $\nabla G(\bm{x}^\star)=\bm{0}$ and solving a global sparse adjoint linear system.

Equation-level differentiation clashes directly with the architecture of modern high-performance block-coordinate solvers such as Vertex Block Descent (VBD), Projective Dynamics (PD), and Extended Position-Based Dynamics (XPBD). These solvers achieve multi-million-vertex throughput precisely by avoiding global matrices: they partition vertices via graph coloring and execute tiny constant-size local solves for a small fixed sweep budget $K$. Applying an equation-level adjoint reintroduces a global sparse matrix or global preconditioned conjugate gradient (PCG) solve on the backward pass, destroying forward locality and making runtime sensitive to material conditioning. Even more fundamentally, at small $K$ where the forward solver has not converged, the equation-level adjoint differentiates the ideal converged equation rather than the finite computation that executed—producing up to $37\%$ relative gradient error at $K=1$.

Rather than differentiating the target stationary equation, this work treats the finite executed block solver itself as the object to differentiate. Because a forward sweep is an ordered composition of local block-implicit updates, the transpose of its Jacobian is simply the reverse composition of each block's local transpose. **Core idea: mirror the forward block-coordinate sweep with a reverse-sweep discrete adjoint composed solely of constant-size $3\times 3$ local solves—sharing the same graph coloring, memory layout, and parallelism with no global linear system—while incorporating the exact safeguard and Hessian-tangent terms required for finite-depth exactness.**

## Method

### Overall Architecture
Instantiated on Vertex Block Descent (VBD), a single implicit step with depth $K$ is modeled as a finite composition $S = S_n \circ \cdots \circ S_1$ of colored Gauss-Seidel vertex updates. During the forward pass, each color class assembles per-vertex gradients and $3\times 3$ Hessian blocks in parallel, solves for saturated local displacements, and writes only the applied displacement and symmetric block entries to a compact replay buffer. During the backward pass, iterations and colors are traversed in strictly reverse order: each vertex subtracts its recorded displacement to restore the exact pre-update linearization state, applies the saturation Jacobian, solves a local $3\times 3$ adjoint system, and scatters gradient-tangent, Hessian-tangent, contact, and parameter contributions back to neighboring vertices and upstream parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Forward State & Parameters<br/>(positions, velocities, Lame, forces)"] --> B["Forward VBD Sweeps<br/>color-parallel 3x3 local solves"]
    B --> C["Minimal Replay Buffer & Isomorphic Schedule<br/>store dx and sym. H (72B/vert/sweep)"]
    C --> D["Reverse-Sweep Block Adjoint<br/>undo dx and solve local 3x3 adjoint"]
    D --> E["Three Finite-Depth Exactness Terms<br/>saturation J + Hessian tangent + no gate"]
    E --> F["Unified Contact Differentiation<br/>IPC log barrier / grid CoM penalty"]
    F --> G["Exact Discrete Gradients<br/>(initial state, materials, forces, rest shape)"]
```

### Key Designs

**1. Reverse-Sweep Block Adjoint: Transposing Forward Local Solves into Reverse Local Solves**

In forward VBD, each vertex update satisfies the local implicit relation $H_i(\bm{x})\Delta\bm{x}_i + \bm{g}_i(\bm{x}) = \bm{0}$ followed by the in-place update $\bm{x}_i^+ = \bm{x}_i^- + \Delta\bm{x}_i$. Viewed as an operator, a finite sweep realizes a block-structured approximate inverse of the global step. Its discrete transpose therefore requires no global inversion $(\nabla^2 G(\bm{x}^\star))^{-\top}$; it applies the local vector-Jacobian product $(\partial S_i)^\top$ of each block in reverse order.

At block $i$, the incoming adjoint $\bar{\bm{x}}_i^+$ splits via the chain rule into a direct identity branch and an implicit branch. Introducing the local adjoint variable $\bm{p}_i$ solved from the $3\times 3$ system $H_i^\top \bm{p}_i = \bar{\bm{x}}_i^+$, the implicit contribution to any upstream variable $z$—whether vertex $i$ itself, an incident neighbor vertex, Lamé parameters $(\mu, \lambda)$, external forces, or rest-shape coordinates—takes the unified form:

$$\left(\frac{d\Delta\bm{x}_i}{dz}\right)^{\!\top}\bar{\bm{x}}_i^+ = -\left(\frac{\partial \bm{g}_i}{\partial z}\right)^{\!\top}\bm{p}_i - \left(\frac{\partial H_i}{\partial z}\right) : \left(\bm{p}_i \Delta\bm{x}_i^{\!\top}\right)$$

The first term is the gradient tangent (stage 1) and the second is the Hessian tangent (stage 2), evaluated as a directional derivative of $H_i$ along $\Delta\bm{x}_i$ without forming any third-order tensor. Theorem 1 proves that under $C^1$ differentiability and invertibility of the local block systems, this reverse sweep is exact for any finite depth $K$ provided the backward replays the identical linearization states. Minimal NumPy instantiations in Appendix B confirm that the same construction transfers to XPBD and Projective Dynamics at machine precision.

**2. Three Finite-Depth Exactness Terms: Saturation Jacobian, Hessian Tangent, and Gate Removal**

Practical block solvers include numerical safeguards whose derivatives vanish as $\|\Delta\bm{x}\|\to 0$. Consequently, dropping them goes completely unnoticed under standard finite-difference checks at converged $K$, yet corrupts gradients severely at the small $K$ used in practice. By verifying against a PyTorch autograd reference at $K=1$, the authors isolate three mandatory ingredients.

First, forward step saturation $\Delta\bm{x} \leftarrow \Delta\bm{x}\,c/(\|\Delta\bm{x}\|+c+\varepsilon)$ introduces a rank-one Jacobian $J = s I - \frac{1}{c r}\Delta\bm{x}\Delta\bm{x}^\top$ (with $r=\|\Delta\bm{x}^{\text{raw}}\|$ and $s=\|\Delta\bm{x}\|/r$), which must transform only the copy of $\bar{\bm{x}}_i^+$ entering the local adjoint solve while leaving the identity branch untouched; meanwhile, downstream Hessian-tangent and parameter contractions must use the unsaturated raw step $\Delta\bm{x}^{\text{raw}}$ recovered by inverting saturation. Second, the Hessian tangent must be retained in the state adjoint rather than only for material parameters: for stable Neo-Hookean elasticity under the positive-definite block approximation, position dependence enters solely through the cofactor gradient vector and reduces to two cross products per incident element, preventing an $O(\|\Delta\bm{x}\|)$ error. Third, validity gates that disable tangent terms when $\det F \le \tau$ must be removed: the forward pass applies no cutoff and the tangent terms contain no division by $\det F$, so gating offers zero numerical protection while causing non-local gradient errors that worsen with mesh refinement.

**3. Minimal Replay Buffer and Isomorphic Parallel Schedule: Tapeless Backpropagation**

Instead of storing an automatic differentiation graph, each forward sweep records only nine `float64` values per active vertex: the applied displacement $\Delta\bm{x}_i^{(k)}$ (3 doubles) and the six independent entries of the symmetric block $H_i^{(k)}$, totaling 72 bytes per vertex per sweep. During the reverse sweep, subtracting $\Delta\bm{x}_i^{(k)}$ reconstructs the pre-update linearization point on the fly so element deformation quantities are recomputed locally rather than stored.

Because distance-1 graph coloring ensures no two vertices of the same color share a tetrahedron, every color class updates in parallel without write hazards in the forward pass and solves its $3\times 3$ adjoints in parallel in the backward pass, scattering off-diagonal neighbor contributions via atomic additions. Forward and backward share the identical vertex star lists, coalesced inverse-rest-metric arrays, and thread schedule. Moreover, state and material gradients reuse the same local solve $H_i^\top \bm{p}_i = \bar{\bm{x}}_i^+$, so enabling parameter gradients adds only constant-cost local contractions.

**4. Unified Contact Differentiation: IPC Log Barrier and Million-Body Grid Penalty**

Rather than differentiating a converged contact potential through a global Hessian as in DiffIPC, the solver folds contact directly into the block-local sweep. For floor and local self-contact, an Incremental Potential Contact (IPC) log barrier $b(d)=-\kappa(d-\hat{d})^2\log(d/\hat{d})$ with lagged downward-only dissipation contributes directly to per-vertex $\bm{g}_i$ and $H_i$; its third derivative is automatically handled by the existing Hessian-tangent term, allowing adjoints to flow through every executed barrier evaluation without any contact-specific linear solver.

For million-body scenes where vertex-level self-collision is intractable, a differentiable center-of-mass penalty handles inter-body contact. A uniform-grid fixed-radius broad phase (sorted cell keys with binary search over 27 neighbor cells) maintains $O(N)$ scaling, and because candidate pair indices carry no gradients, differentiability flows cleanly through the ReLU/softplus overlap forces back to each body's vertices.

### Loss & Training
Both NVIDIA Warp and fused CUDA C++ backends run end-to-end in `float64` and expose GPU-resident tensor interfaces for outer optimization loops (roughly $4\times$ faster than host-copied arrays). Kernel fusion makes the CUDA C++ path $7\text{--}22\times$ faster than Warp while agreeing to $10^{-16}$ on forward states and gradients. Inverse problems are optimized with Adam and backpropagation through time; for the 240-step $10^6$-body rollout, memory is bounded via gradient checkpointing every 5 steps, chunked mega-mesh execution (65,536 bodies per chunk), gradient norm clipping at 5, Huber trajectory loss, and sigmoid reparameterization for bounded shear modulus $\mu$.

## Key Experimental Results

### Main Results
In a controlled single-GPU, single-process benchmark (RTX 4090 Laptop, $|V|=115$, 345 DoF, 4 rollout steps) with forward trajectories verified identical to $10^{-16}$, relative gradient errors against the unrolled PyTorch autograd reference across solver depths $K$ are:

| Solver Depth $K$ | Residual $\|\nabla G(\bm{x}^\star)\|$ | Ours (Reverse Sweep) | Global Adj. (Assembled) | Global Adj. (Matrix-Free) |
|------|------|------|------|------|
| 1 | $1.6\times 10^{-1}$ | **$3.6\times 10^{-15}$** | $3.7\times 10^{-1}$ | $3.7\times 10^{-1}$ |
| 5 | $4.7\times 10^{-9}$ | **$3.3\times 10^{-15}$** | $2.3\times 10^{-5}$ | $2.3\times 10^{-5}$ |
| 20 | $1.0\times 10^{-14}$ | **$2.1\times 10^{-15}$** | $9.7\times 10^{-10}$ | $1.6\times 10^{-10}$ |

Backward runtime and peak memory on the same controlled setup ($|V|=115$, $K=20$, 4 rollout steps):

| Backward Route | Time (ms) | Peak Memory (MB) | PCG Iters | Gradient Error |
|------|------|------|------|------|
| Ours (Reverse Sweep) | **28.5** | **0.9** | n/a | $2.1\times 10^{-15}$ |
| Unrolled AD (Reference) | 939.9 | 64.3 | n/a | n/a |
| Global Adjoint (Assembled) | 257.6 | 19.8 | 36 | $9.7\times 10^{-10}$ |
| Global Adjoint (Matrix-Free) | 89.4 | 17.7 | 40 | $1.6\times 10^{-10}$ |

Across 8 inverse-problem benchmarks (cantilever and dress $\mu,\lambda$ identification, silhouette matching, flag wind control, bouncing cube/bunny initial-state optimization, and contact-rich "Cover the Spot" soft-disk planning), the gradients drive Adam reliably: material identification achieves $<0.25\%$ error ($\le 0.03\%$ on dress draping via a two-stage schedule), and Cover the Spot reduces uncovered target area from $89\%$ to $0.0\%$ in under 40 s. At extreme scale on a single H100 (80 GB), joint optimization of initial velocities and shear moduli for $10^6$ contact-coupled tetrahedralized cubes (~8M vertices, ~6M tetrahedra) over 240 implicit steps cuts the Huber loss by $87\%$ ($1.03\times 10^6 \to 1.31\times 10^5$) within ~74 GB peak memory.

### Ablation Study
Removing each of the three finite-depth exactness terms at $K=1$ reveals errors that worsen under mesh refinement:

| Config | $|V|=26$ | $|V|=115$ | $|V|=631$ | Note |
|------|------|------|------|------|
| Full adjoint (Ours) | **$4.2\times 10^{-16}$** | **$5.1\times 10^{-16}$** | **$9.1\times 10^{-16}$** | Machine precision across all resolutions |
| w/o saturation Jacobian (i) | $7.7\times 10^{-2}$ | $1.6\times 10^{-1}$ | $2.6\times 10^{-1}$ | Up to $26\%$ error; grows with refinement |
| w/o Hessian tangent (ii) | $2.9\times 10^{-4}$ | $8.2\times 10^{-3}$ | $1.1\times 10^{-1}$ | Leaves $O(\|\Delta\bm{x}\|)$ error in state adjoint |
| with validity gate $\det F>0.5$ (iii) | $4.2\times 10^{-16}$ | $8.2\times 10^{-3}$ | $1.2\times 10^{-1}$ | Invisible on coarse mesh; jumps to $12\%$ on fine mesh |

### Key Findings
- **Finite-depth exactness and stiffness immunity**: At $K=1$, equation-level adjoints are off by $37\%$ because they differentiate a different (converged) function. Moreover, when material stiffness increases ($\mu=\lambda=5\times 10^5$), PCG iterations jump to 233 and equation-level backward time balloons to 247–389 ms, whereas the reverse sweep's cost is completely invariant to material conditioning.
- **Subtle defects hide at convergence and explode under refinement**: All three ablated defects vanish as $K\to\infty$, and the $\det F>0.5$ gate is exact ($4.2\times 10^{-16}$) on the coarsest mesh because no element approaches inversion until refinement activates it. Checking against autograd at $K=1$ catches all three immediately.
- **Near-1:1 backward-to-forward ratio and linear memory**: Across a full $K\times |V|$ scaling grid on an RTX A6000 up to $|V|=201{,}341$, once vertex work amortizes kernel-launch overhead, the backward/forward time ratio stays in $0.96\text{--}1.14\times$, and allocator peak memory scales linearly with $K|V|$ at $3.6\text{--}4.6\text{ KB}$ per vertex per sweep (the replay tape itself is 72 bytes/vertex/sweep). At $|V|=27{,}169$ peak memory is 1,074 MB, compared to ~100 GB reported by DiffIPC at $|V|=9{,}939$ (cross-paper reference).

## Highlights & Insights
- **Structural duality between forward and backward sweeps**: Rather than merely supplying a custom VJP, the paper reframes differentiable implicit simulation around preserving solver locality—turning the backward pass into a solver of the exact same shape as the forward pass and pushing differentiable elastodynamics from ~30k DoF to 8M vertices on one GPU.
- **Actionable failure analysis of finite-depth adjoints**: Documenting three real bugs from the authors' own implementation (saturation Jacobian, state Hessian tangent, and harmful $\det F$ gating) along with their empirical error laws provides a concrete verification blueprint for anyone authoring custom discrete adjoints.
- **Broad transferability across block-coordinate methods**: Any iterative simulator built from differentiable, invertible local block updates—including XPBD and Projective Dynamics—can adopt the same minimal-replay, reverse-sweep adjoint construction without forming global linear systems.

## Limitations & Future Work
- **Full evaluation restricted to one solver family**: High-performance GPU kernels and million-body benchmarks are implemented only for VBD; XPBD and PD transfer is verified on small NumPy spring systems for exactness rather than GPU throughput.
- **Frictional contact and bitwise determinism**: Coulomb friction with stick-slip active-set transitions is left to future work. Additionally, atomic-add neighbor scatters make run-to-run gradients vary at `float64` round-off rather than being bitwise identical.
- **Converged-solution sensitivity trade-off**: Applications that specifically require the derivative of a fully converged equilibrium rather than the executed finite-sweep trajectory remain better served by equation-level implicit differentiation.

## Related Work & Insights
- **vs Unrolled AD (DiffTaichi / gradSim)**: Unrolled AD also differentiates the executed finite program exactly, but stores the full elementary operation tape; replacing the graph with a 72-byte/vertex/sweep replay buffer yields a $33\times$ speedup and $71\times$ memory reduction at identical machine precision.
- **vs Equation-Level Implicit Differentiation (DiffPD / DiffCloth / DiffQN / DiffIPC)**: These methods achieve $O(1)$ memory in solver depth via the implicit function theorem, but reintroduce global sparse solves or PCG loops whose cost grows with stiffness and whose gradients deviate by up to $37\%$ at small $K$; reverse-sweep adjoints trade a small linear replay buffer for global-matrix-free, conditioning-independent, finite-depth exact gradients.
- **vs DiffXPBD**: DiffXPBD also provides analytic local gradients for constraint projections, but its forward pass is position-based rather than variational energy minimization; this paper establishes a general block-implicit adjoint principle (Theorem 1) and instantiates it on variational elastodynamics with IPC barriers at multi-million-vertex scale.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean, principled solver-level reverse-sweep adjoint framework that resolves the core tension between locality and differentiability in implicit physics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Controlled same-codebase/same-GPU comparisons, finite-depth ablations, diverse inverse problems, cross-solver verification, and a $10^6$-body GPU stress test.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition, transparent reporting of null results (Appendix G) and earlier implementation bugs, and thorough reproducibility details.
- Value: ⭐⭐⭐⭐⭐ Breaks the long-standing memory and scale ceiling of differentiable elastodynamics, offering immediate impact for graphics, robotics, and scientific computing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] $\partial^\infty$-Grid: A Neural Differential Equation Solver with Differentiable Feature Grids](../../ICLR2026/physics/boldsymbolpartialinfty-grid_a_neural_differential_equation_solver_with_different.md)
- [\[NeurIPS 2025\] Simulation-Based Inference for Neutrino Interaction Model Parameter Tuning](../../NeurIPS2025/physics/simulation-based_inference_for_neutrino_interaction_model_parameter_tuning.md)
- [\[ICLR 2026\] OrthoSolver: A Neural Proper Orthogonal Decomposition Solver For PDEs](../../ICLR2026/physics/orthosolver_a_neural_proper_orthogonal_decomposition_solver_for_pdes.md)
- [\[ICLR 2026\] GenSR: Symbolic Regression based on Equation Generative Space](../../ICLR2026/physics/gensr_symbolic_regression_based_on_equation_generative_space.md)
- [\[ICLR 2027\] Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space](learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi.md)

</div>

<!-- RELATED:END -->
