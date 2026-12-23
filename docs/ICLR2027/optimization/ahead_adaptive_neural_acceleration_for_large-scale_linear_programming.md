---
title: >-
  [Paper Note] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming
description: >-
  [ICLR 2027][Optimization & Theory][Linear Programming] AHEAD accelerates large-scale first-order LP solvers via a weight-shared step-size predictor on 10 solver-native statistics and a learned handoff policy, achieving 6.5x-11.6x end-to-end speedups over Gurobi GPU PDHG.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Linear Programming
  - Learning to Optimize
  - Primal-Dual Hybrid Gradient
date: 2026-12-19
content_hash: 7fa18b56a6c09a5b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/ahead_adaptive_neural_acceleration_for_large-scale_linear_programming/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/ahead_adaptive_neural_acceleration_for_large-scale_linear_programming/) for clean math rendering, diagrams, and cross-venue search.

# AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming

**Conference**: ICLR 2027  
**arXiv**: [2610.36321](https://arxiv.org/abs/2610.36321)  
**OpenReview**: [https://openreview.net/forum?id=hRi4lYK2Y7](https://openreview.net/forum?id=hRi4lYK2Y7)  
**Area**: Optimization & Theory  
**Keywords**: Large-Scale Linear Programming, Learning to Optimize, Primal-Dual Hybrid Gradient, Adaptive Step-Size Prediction, End-to-End Neural Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/ahead_adaptive_neural_acceleration_for_large-scale_linear_programming/](https://en.papernotes.org/ICLR2027/optimization/ahead_adaptive_neural_acceleration_for_large-scale_linear_programming/)  

## TL;DR
AHEAD accelerates large-scale first-order linear programming solvers using a weight-shared step-size predictor over 10 solver-native statistics paired with a learned handoff policy that adapts the warm-start horizon per instance and target accuracy, achieving 6.5×–11.6× end-to-end speedups over cold-start Gurobi GPU PDHG on packing LPs up to $10^7$ variables.

## Background & Motivation
Large-scale linear programs (LPs) with millions of variables and constraints strain the time and memory budgets of classical factorization-based interior-point methods. First-order methods such as the primal-dual hybrid gradient (PDHG) and its practical solver PDLP scale to this regime by relying only on sparse matrix-vector multiplications, but they often require many iterations to reach tight tolerances. Their convergence speed depends heavily on primal and dual step sizes: conservative choices prolong an oscillatory early exploration phase, whereas aggressive choices risk instability. Learning-to-optimize (L2O) methods attempt to exploit recurring structure across related instances to predict warm starts or unroll solver trajectories (e.g., PDHG-Net) and cut down solver iterations.

Reducing solver iterations, however, does not guarantee a shorter end-to-end solve. End-to-end neural acceleration consists of two stages—the neural warm-start phase and the subsequent classical solver refinement—and both contribute to wall-clock time. Existing unrolled accelerators such as PDHG-Net use a fixed number of layers where each layer processes every variable and constraint to predict primal-dual iterates directly in place of native updates. Consequently, per-iteration inference grows with problem size and rollout depth, approximate predictions still require non-trivial solver refinement to restore feasibility or reach high accuracy, and a fixed compute budget cannot adapt to instance difficulty or target tolerance, hurting generalization across scales and distributions. Inference and refinement overhead can easily offset or exceed the time saved from fewer iterations.

This raises the central question: what neural accelerator design delivers genuine end-to-end speedups on large-scale LPs across problem sizes, distributions, and target accuracies? The authors observe that PDHG's native primal-dual update directions are already reliable, while optimal step sizes are hard to tune with hand-crafted rules, and modern solvers already compute compact diagnostic quantities for residuals, local stability, and trajectory progress. **Core idea: preserve PDHG's native update rule and only rescale its primal/dual step sizes via a lightweight weight-shared predictor reading 10 solver-native statistics, paired with a learned handoff policy that decides online when to transfer the warm-start iterate back to the classical solver.**

## Method

### Overall Architecture
AHEAD splits an LP solve into a neural warm-start phase of $K$ iterations followed by native solver continuation, directly targeting the total end-to-end wall-clock time $\mathcal{T}_i(\theta, K; \epsilon) = T_{\mathrm{warm}}(K) + T_{\mathrm{solver}}(\mathbf{z}_{i,K}; \epsilon)$. At each warm-start iteration, AHEAD extracts a fixed 10-dimensional state from the solver's intermediate quantities, feeds it into a weight-shared step-size predictor to obtain two positive step-size multipliers, and executes a standard PDHG update with the rescaled step sizes. After each step, a learned handoff policy reads the log-gaps between current convergence criteria and the target tolerance $\epsilon$, predicts the normalized end-to-end time of stopping now versus continuing, and hands the primal-dual iterate directly to the underlying solver (via `PStart`/`DStart` in Gurobi) as soon as stopping is predicted to be faster (or upon reaching $K_{\max}$), letting the native solver finish under its own termination criterion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["LP Instance & Target Tolerance ε"] --> B["10-Dimensional Solver-Native State<br/>Feasibility / Stability / Scaling / Trajectory"]
    B --> C["Weight-Shared Step-Size Predictor<br/>Predict Primal & Dual Multipliers"]
    C --> D["Native PDHG Update<br/>Rescale Step Sizes Only"]
    D --> E{"Learned Handoff Policy<br/>Is Handoff Faster Now?"}
    E -->|Continue Warm Start| B
    E -->|Hand Off Iterate| F["Native Solver Continuation<br/>Converge to Target ε"]
```

### Key Designs

**1. 10-Dimensional Solver-Native State: dimension-agnostic, near-zero-cost progress signals**

Unrolled neural LP solvers incur heavy inference overhead because every layer operates over all variables and constraints. AHEAD avoids this completely by feeding its controller a fixed 10-dimensional vector $\mathbf{s}_k$ built purely from intermediate quantities already computed inside PDLP, making feature extraction both cheap and invariant to problem dimensions $(m, n)$. The ten statistics fall into four groups aligned with PDLP's own mechanisms: feasibility tracks log-scaled primal and dual constraint residuals ($\bar{r}_k^{\mathrm{p}}, \bar{r}_k^{\mathrm{d}}$) to distinguish early exploration from late refinement; local stability mirrors PDLP's step-acceptance check $\mathcal{M}_k / \eta_k - \mathcal{N}_k \ge 0$ (where $\mathcal{M}_k$ is the weighted iterate movement and $\mathcal{N}_k = \langle A\Delta x_k, \Delta y_k \rangle$ is the primal-dual interaction) via $\mathcal{M}_k, \mathcal{N}_k$, step utilization $\mathcal{U}_k = \eta_k \mathcal{N}_k / \mathcal{M}_k$, and the bounded ratio $\mathcal{S}_k = \tanh(\mathcal{N}_k / \mathcal{M}_k)$; primal-dual scaling provides the detrended log primal weight $\bar{\omega}_k = \log \omega_k - 0.8 \log(n/m)$ to guide how steps are split; and local trajectory uses cosine similarities between consecutive updates ($C_k^x, C_k^y$) together with the log movement-norm ratio $\rho_k$ to detect steady progress (near $+1$) versus oscillation (near $-1$).

Crucially, these trajectory cosines replace the expensive normalized duality gap that PDLP can only evaluate periodically for restarts. Because cosine similarities are cheap to compute at every iteration, AHEAD suppresses early spiraling on the fly and never needs restarts during the warm-start phase.

**2. Weight-Shared Step-Size Predictor: preserve native update directions with arbitrary rollout depth**

Directly predicting high-dimensional primal-dual iterates inflates parameter count and inference latency while risking feasibility violations under distribution shift. Instead, AHEAD uses a compact tanh-MLP $f_\theta$ that maps $\mathbf{s}_k$ to two scalar log-multipliers $[\ell_k^{\mathrm{p}}, \ell_k^{\mathrm{d}}]^\top = f_\theta(\mathbf{s}_k)$, exponentiates them to positive multipliers $(u_k^{\mathrm{p}}, u_k^{\mathrm{d}})$, and rescales the solver's native step sizes during the warm-start phase:

$$(\tilde{\tau}_k, \tilde{\sigma}_k) = \begin{cases} (u_k^{\mathrm{p}} \tau_k,\; u_k^{\mathrm{d}} \sigma_k), & k < K_i, \\ (\tau_k,\; \sigma_k), & k \ge K_i. \end{cases}$$

This design brings three concrete advantages: inference cost per iteration is $O(1)$ regardless of whether an LP has $10^4$ or $10^7$ variables; every iterate remains a valid PDHG iterate fully aligned with the underlying solver so it can be handed off at any step; and sharing $\theta$ across iterations turns the accelerator into a recurrent refinement loop that runs for any horizon rather than being locked to a fixed unrolled depth.

**3. Learned Handoff Policy: threshold-free online stopping for end-to-end wall-clock time**

Even with an arbitrary-horizon predictor, choosing the right handoff iteration $K_i$ is critical: stopping too early forfeits early acceleration, while stopping too late wastes warm-start iterations with diminishing returns, and the optimal horizon $K_i^\star$ varies with both the instance and target accuracy $\epsilon$. AHEAD trains a lightweight MLP $g_\varphi$ that reads a handoff state $\mathbf{h}_k$ centered on the log-gaps between the solver's three termination criteria (relative primal residual $e_k^{\mathrm{p}}$, relative dual residual $e_k^{\mathrm{d}}$, and relative duality gap $e_k^{\mathrm{g}}$) and the target tolerance $\epsilon$:

$$\Delta_k^j(\epsilon) = \log \frac{e_k^j + \delta}{\epsilon + \delta}, \qquad j \in \{\mathrm{p}, \mathrm{d}, \mathrm{g}\}.$$

Including $\epsilon$ explicitly allows a single policy to adapt across accuracy levels. The network predicts two normalized end-to-end runtimes $[\widehat{Q}_{\mathrm{handoff}}(\mathbf{h}_k), \widehat{Q}_{\mathrm{continue}}(\mathbf{h}_k)] = g_\varphi(\mathbf{h}_k)$—the ratio of total solve time to cold-start time if handing off now versus at the best future step. AHEAD hands off at the first iteration where $\widehat{Q}_{\mathrm{handoff}}(\mathbf{h}_k) \le \widehat{Q}_{\mathrm{continue}}(\mathbf{h}_k)$ (or at $K_{\max}$). Because both heads estimate the exact same normalized quantity, no manual threshold is needed, and the native solver guarantees every returned solution satisfies $\epsilon$.

### Loss & Training
Training proceeds in two stages. First, the step-size predictor $f_\theta$ is trained via **multi-horizon random-horizon rollouts** so that it produces high-quality warm starts at any potential handoff point. Each mini-batch samples a shared horizon $K \sim \mathcal{U}(\mathcal{H})$ from $\mathcal{H} = \{8, 16, 32, 64, 128\}$ and minimizes the normalized squared primal-dual distance to an optimal solution $(\mathbf{x}_i^\star, \mathbf{y}_i^\star)$:

$$\min_{\theta}\; \mathbb{E}_{i \sim \mathcal{D}}\,\mathbb{E}_{K \sim \mathcal{U}(\mathcal{H})}\left[\frac{\|\hat{\mathbf{x}}_i^K - \mathbf{x}_i^\star\|_2^2}{\|\mathbf{x}_i^\star\|_2^2 + \delta} + \frac{\|\hat{\mathbf{y}}_i^K - \mathbf{y}_i^\star\|_2^2}{\|\mathbf{y}_i^\star\|_2^2 + \delta}\right].$$

The output layer of $f_\theta$ is zero-initialized so training begins at $(u_k^{\mathrm{p}}, u_k^{\mathrm{d}}) = (1, 1)$ (the solver's native step sizes). Optimization uses Adam (learning rate $10^{-3}$, cosine annealing, 200 epochs, batch size 8) with gradient clipping to prevent pathological errors from destabilizing updates.

Second, because wall-clock time is non-differentiable, $f_\theta$ is frozen and rolled out on training instances while running the actual solver to termination from each candidate handoff step $k$ to measure normalized end-to-end time $C_i(k) = \mathcal{T}_i(\theta, k; \epsilon) / \mathcal{T}_{i, \mathrm{cold}}$. The handoff policy $g_\varphi$ is then fitted by MSE regression onto targets $Q_{i,\mathrm{handoff}}(k) = C_i(k)$ and $Q_{i,\mathrm{continue}}(k) = \min_{k < j \le K_{\max}} C_i(j)$.

## Key Experimental Results

### Main Results
End-to-end acceleration on synthetic packing LPs (trained on $n \in [10^5, 10^6]$ variables) with the Gurobi GPU-PDHG backbone at $\epsilon = 10^{-4}$ (aggregate speedup = total cold-start time / total end-to-end time, including inference and presolve):

| Method | IID ($n=50$) Speedup / Time | Size Shift ($10^6\text{--}10^7$ vars, $n=20$) | Unseen Distribution ($n=20$) |
|------|------|------|------|
| Cold PDHG (Gurobi) | 1.00× / 18.2 s | 1.00× / 5.3 s | 1.00× / 3.2 s |
| Best validation $K$ ($K=32$) | 5.63× / 3.2 s | 5.09× / 1.1 s | 3.25× / 0.99 s |
| PDHG-Net (Li et al., 2024) | 1.23× / 14.8 s | 1.18× / 4.5 s | 1.06× / 3.1 s |
| **AHEAD** | **11.07× / 1.6 s** | **11.59× / 0.46 s** | **6.48× / 0.50 s** |
| Per-instance optimal $K^\star$ | 12.36× / 1.5 s | 12.75× / 0.42 s | 7.06× / 0.46 s |

Across 60 held-out packing LPs partitioned by cold-start runtime into Easy, Medium, and Hard tiers, AHEAD achieves roughly **9×, 11×, and 12×** speedups respectively (compared to ~3×, ~5×, and ~8× for fixed $K=32$, while OR-Tools PDLP and PDHG-Net fall below cold-start Gurobi). On Barabási–Albert PageRank LPs, AHEAD also delivers strong gains that grow with problem size.

### Ablation Study
Cumulative ablation of the four solver-state feature groups (metric: average total iterations):

| Input State Config | Total Steps ↓ | Incremental Gain $\Delta$ (%) ↑ |
|------|------|------|
| Fixed stepsize | 104.4 | – |
| ++ Residuals | 92.5 | 11.4 |
| ++ Movement/nonlinearity | 80.4 | 13.1 |
| ++ Primal weight $\omega_k$ | 79.3 | 1.4 |
| ++ Cosine geometry (AHEAD) | **76.8** | 3.2 |

Controller architecture ablation with fixed solver state and training objective:

| Controller Architecture | Total Steps ↓ | Continuation Steps ↓ |
|------|------|------|
| 5 layers, width 64 (unshared) | 68.5 | 36.5 |
| 7 layers, width 128 (unshared) | 72.9 | 40.9 |
| **Weight-shared (AHEAD)** | **67.8** | **35.8** |

### Key Findings
- **Local stability features drive the largest gain**: Every feature group contributes positively (26.4% total step reduction over fixed step size), with movement/nonlinearity ($\mathcal{M}_k, \mathcal{N}_k, \mathcal{U}_k, \mathcal{S}_k$) providing the single biggest drop (13.1%), showing that exposing PDLP's local stability limit is essential for learning aggressive yet stable step sizes.
- **Weight sharing beats higher capacity**: Expanding an unshared controller from 5×64 to 7×128 worsens total steps from 68.5 to 72.9, whereas sharing parameters across iterations achieves the best result (67.8 total, 35.8 continuation), matching the iteration-invariant structure of PDHG.
- **Adaptive handoff closely tracks the per-instance oracle**: AHEAD reaches 11.07× / 11.59× / 6.48× versus the oracle $K^\star$ at 12.36× / 12.75× / 7.06×, roughly doubling the speedup of the best fixed validation horizon ($K=32$).
- **Complementary to native refinement rather than dependent on it**: Even with handoff disabled, AHEAD drives the primal residual below the target tolerance on its own (whereas PDHG-Net plateaus above it); enabling adaptive handoff further shortens total runtime by letting the native solver finish high-precision refinement.

## Highlights & Insights
- **Step-size control instead of iterate prediction**: Restricting the neural network to output two scalar multipliers from 10 solver-native statistics collapses per-step inference to $O(1)$, maintains exact alignment with commercial solvers, and unlocks strong zero-shot generalization to $10^7$-variable instances.
- **Threshold-free Q-regression over actual wall-clock time**: Unlike adaptive computation methods (ACT / PonderNet) that halt based on internal network confidence, AHEAD regresses both "handoff now" and "continue" onto real normalized end-to-end runtimes, directly accounting for post-handoff solver cost without tuning any stopping threshold.
- **Transferable solver-plugin blueprint**: The recipe of reusing native solver diagnostics, learning a weight-shared parameter controller, and training a wall-clock-aware handoff policy transfers naturally to step-size, penalty, or restart control in ADMM, Douglas-Rachford, and large-scale QP/SDP first-order solvers.

## Limitations & Future Work
- **Evaluation limited to synthetic LP families**: Experiments cover synthetic packing LPs and Barabási–Albert PageRank LPs, leaving heterogeneous, ill-conditioned real-world LP benchmarks (e.g., Mittelmann / Netlib / MIPLIB relaxations) untested; the authors note extending to real-world LPs and other first-order solvers as future work.
- **Offline label collection overhead**: Stage 1 requires optimal solutions $(\mathbf{x}_i^\star, \mathbf{y}_i^\star)$ and Stage 2 requires running the solver to termination from every candidate handoff step $k$ to record $C_i(k)$, which could be costly on very hard real-world instances.
- **No explicit safeguard analysis for ill-conditioned or infeasible LPs**: Because restarts and step-rejection loops are disabled during the warm-start phase, extreme condition numbers or infeasible/unbounded instances could destabilize learned multipliers; adding lightweight safety clipping or fallback checks is a natural safeguard.

## Related Work & Insights
- **vs PDHG-Net (Li et al., 2024)**: PDHG-Net unrolls a fixed-depth GNN that processes every variable and constraint to predict primal-dual iterates directly, yielding only 1.06×–1.23× end-to-end speedup on packing LPs due to inference cost and distribution sensitivity. AHEAD operates on a 10-D scalar state, predicts only step-size multipliers, and adapts rollout depth per instance.
- **vs PDLP / cuPDLP (Applegate et al., 2021; Lu & Yang, 2025)**: PDLP accelerates PDHG with hand-designed adaptive step sizes, restarts, and primal weighting, but cannot learn from instance families. AHEAD reuses PDLP's diagnostic signals to learn faster early-stage step sizes and hands off cleanly to PDLP/Gurobi for high-accuracy completion.
- **vs Adaptive Computation (ACT / PonderNet / Learning to Stop)**: Standard dynamic-depth networks stop based on prediction confidence alone, whereas AHEAD's handoff policy incorporates LP feasibility/gap tolerances and directly optimizes total end-to-end time including subsequent classical solver refinement.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Distilling neural LP acceleration into 10-D native diagnostics, weight-shared step-size scaling, and wall-clock handoff control is crisp and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Strong coverage of size shift, distribution shift, difficulty tiers, tolerances, and ablations, though real-world LP benchmarks (e.g., Mittelmann/Netlib) are still missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, clean derivations of the state features and two-stage training, and cohesive empirical analysis.
- Value: ⭐⭐⭐⭐☆ Offers a practical, lightweight blueprint for achieving genuine end-to-end neural speedups on large-scale first-order optimization solvers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Whitening Improves Robustness to Spurious Correlations in Linear Probes](whitening_improves_robustness_to_spurious_correlations_in_linear_probes.md)
- [\[ICLR 2026\] From Sequential to Parallel: Reformulating Dynamic Programming as GPU Kernels for Large-Scale Stochastic Combinatorial Optimization](../../ICLR2026/optimization/from_sequential_to_parallel_reformulating_dynamic_programming_as_gpu_kernels_for.md)
- [\[ICLR 2027\] DCEmbed: Scalable Optimization over Neural Surrogates](dcembed_scalable_optimization_over_neural_surrogates.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)

</div>

<!-- RELATED:END -->
