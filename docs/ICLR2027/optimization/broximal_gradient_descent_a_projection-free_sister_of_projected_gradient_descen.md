---
title: >-
  [Paper Note] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent
description: >-
  [ICLR 2027][Optimization & Theory][Projection-Free Optimization] Broximal Gradient Descent (BroxGD) replaces the quadratic proximity penalty in Projected Gradient Descent with a hard trust-region ball constraint, matching ProjGD convergence rates without projections or domain-diameter dependence.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Projection-Free Optimization
  - Constrained Optimization
  - Linear Minimization Oracle
date: 2026-12-19
content_hash: ae3d99bb1fe52161
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/) for clean math rendering, diagrams, and cross-venue search.

# Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent

**Conference**: ICLR 2027  
**arXiv**: [2605.08850](https://arxiv.org/abs/2605.08850)  
**OpenReview**: [https://openreview.net/forum?id=qcR1vctbGZ](https://openreview.net/forum?id=qcR1vctbGZ)  
**Area**: Optimization & Theory  
**Keywords**: Constrained Optimization, Projection-Free Optimization, Broximal Operator, Local Linear Minimization, Convergence Analysis  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/](https://en.papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/)  

## TL;DR
This paper introduces Broximal Gradient Descent (BroxGD), a forward-backward constrained optimization method that replaces the quadratic proximity penalty of Projected Gradient Descent with a hard local ball constraint, achieving ProjGD-style diameter-free convergence rates via local linear minimization without projections.

## Background & Motivation
Constrained optimization $\min_{x \in \mathcal{X}} f(x)$ underpins structured learning, statistical estimation, and safety-critical machine learning. Classical first-order algorithms face a well-known divide. Projected Gradient Descent (ProjGD) enjoys unconstrained-GD-like convergence guarantees that are independent of the domain diameter and apply seamlessly to unbounded sets, yet computing Euclidean projections onto sets such as correlation matrices or complex polytopes can be computationally prohibitive. Conversely, Frank–Wolfe (FW) avoids projections by querying a global linear minimization oracle (LMO), but requires compact constraint sets, incurs a worst-case rate scaling with the squared diameter $\mathcal{D}_{\mathcal{X}}^2$, fails to achieve linear convergence under strong convexity alone without geometric constants, and can diverge when directly applied with subgradients on nonsmooth objectives.

The central tension is that projection-based methods deliver clean, geometry-independent oracle complexity at the expense of costly global projections, whereas classical global LMO methods eliminate projections at the cost of diameter dependence and slower convergence. Renewed practical interest in LMO-based deep learning optimizers such as Muon, Scion, and Gluon makes bridging this gap between projection-free updates and ProjGD-level convergence theory especially timely.

Building on the Ball-Proximal ("Broximal") Point Method of Gruntkowska et al. (2025), the authors view ProjGD as forward-backward splitting on $f + \iota_{\mathcal{X}}$ where the linearized model is regularized by a soft quadratic movement penalty $\frac{1}{2\gamma_k}\|z - x_k\|^2$, and ask what happens if that penalty is replaced by a hard ball constraint $\|z - x_k\| \le t_k$. **Core idea: define Broximal Gradient Descent (BroxGD) as minimizing the linearized objective over the intersection of the constraint set and a local Euclidean ball $\mathcal{X} \cap \mathbb{B}(x_k, t_k)$, accompanied by a comprehensive convergence theory across convex, nonsmooth, strongly convex, and nonconvex regimes.**

## Method

### Overall Architecture
BroxGD reformulates the constrained problem as the composite objective $\min_{x \in \mathbb{R}^d} f(x) + \iota_{\mathcal{X}}(x)$. At iteration $k$, starting from a feasible iterate $x_k \in \mathcal{X}$, the method computes the gradient $g_k = \nabla f(x_k)$ (or a subgradient in the nonsmooth setting) to form the linearized composite model $m_k(z) = \langle g_k, z - x_k \rangle + \iota_{\mathcal{X}}(z)$. It then chooses a trust-region radius $t_k \ge 0$ according to a prescribed schedule or an online backtracking loop, and queries a local linear minimization oracle over $\mathcal{X} \cap \mathbb{B}(x_k, t_k)$ to produce the next feasible iterate $x_{k+1}$. When $\mathcal{X} = \mathbb{R}^d$, the update naturally reduces to normalized gradient descent with effective stepsize $t_k / \|\nabla f(x_k)\|$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current feasible iterate x_k"] --> B["Compute gradient or subgradient g_k"]
    B --> C["Radius Selection<br/>Fixed / Geometric / Polyak / Backtracking"]
    C --> D["Broximal Forward-Backward Step<br/>Local LMO over X ∩ B(x_k, t_k)"]
    D -->|Backtracking test fails| C
    D -->|Step accepted| E["Next feasible iterate x_{k+1}"]
```

### Key Designs

**1. Broximal Forward-Backward Step: Replacing soft quadratic penalties with a hard trust-region ball**

Classical forward-backward splitting (ProjGD) minimizes $m_k(z) + \frac{1}{2\gamma_k}\|z - x_k\|^2$, forcing a quadratic projection onto $\mathcal{X}$. BroxGD instead applies the broximal operator directly to the linearized composite model $m_k$, imposing a hard Euclidean ball constraint centered at the current iterate $x_k$:

$$
x_{k+1} \in \mathop{\arg\min}_{z \in \mathcal{X} \cap \mathbb{B}(x_k, t_k)} \langle \nabla f(x_k), z \rangle
$$

As clarified in Appendix A, this is distinct from taking a forward gradient step and then applying a broximal operator to $\iota_{\mathcal{X}}$ alone; keeping the ball centered at $x_k$ preserves feasibility directly inside the linear subproblem. From a monotone inclusion perspective, the Euclidean penalty term $\frac{1}{\gamma_k}(x_{k+1} - x_k)$ is replaced by the normal cone $N_{\mathbb{B}(x_k, t_k)}(x_{k+1})$. Because the local ball is compact, the subproblem is always well-posed even when $\mathcal{X}$ is unbounded (such as the positive semidefinite cone), removing the compactness and diameter requirements of Frank–Wolfe.

**2. One-Step Localization Geometry: Projection-free distance contraction via admissible radii**

To explain why a purely linear local minimization step drives iterates toward a constrained minimizer $x_\star$, Theorem 3.1 establishes a convexity-free geometric lemma. Whenever the radius $t_k > 0$ satisfies either the Type I admissibility condition $t_k \le \langle \nabla f(x_k), x_k - x_\star \rangle / \|\nabla f(x_k)\|$ or the Type II condition (using the gradient difference $\nabla f(x_k) - \nabla f(x_\star)$), $x_\star$ cannot lie in the interior of $\mathbb{B}(x_k, t_k)$, the update lands strictly on the boundary $\|x_{k+1} - x_k\| = t_k$, and the squared distance to $x_\star$ strictly decreases:

$$
\|x_{k+1} - x_\star\|^2 \le \|x_k - x_\star\|^2 - t_k^2
$$

Intuitively, admissibility ensures that even the largest linear decrease inside the ball cannot cross the hyperplane through $x_\star$ orthogonal to the gradient; combining this with normal-cone optimality yields $\langle x_{k+1} - x_k, x_{k+1} - x_\star \rangle \le 0$ without invoking a projection. Furthermore, Proposition B.1 constructs an explicit counterexample showing that the relaxed local linear oracle (LLOO with $\rho > 1$) of Garber and Hazan (2016) can increase distance to $x_\star$ under any damping $\alpha \in (0, 1]$, isolating the geometric sharpness unique to exact local ball minimization.

**3. Multi-Regime Radius Selection: From certified fixed schedules to observable radius backtracking**

The paper organizes radius selection into practical implementable rules and solution-dependent theoretical benchmarks. Among practical schedules (Theorems 3.2 and 3.3), given only a certified initial-distance bound $R \ge R_0$ and budget $K$, a constant radius $t_k = R / \sqrt{K}$ (requiring no knowledge of $L$) achieves $\mathcal{O}(LR^2/K)$ best-iterate objective error for smooth convex objectives, while $t_k = GR / (\sqrt{K}\|\nabla f(x_k)\|)$ achieves $\mathcal{O}(GR/\sqrt{K})$ under $G$-bounded gradients. For $L$-smooth and $\mu$-strongly convex objectives with a certified initial gap bound $C_0 \ge \Delta_0$, a predetermined geometric schedule $t_k = \sqrt{\frac{\mu C_0}{2L^2}}(1 - \frac{\mu}{4L})^{k/2}$ guarantees global linear convergence with one local solve per iteration.

To eliminate the need for a prescribed horizon $K$, distance bound $R_0$, or strong convexity constant $\mu$, Algorithm 2 introduces radius backtracking (Theorem 3.6). Holding the current gradient $a_k = \nabla f(x_k)$ fixed, the inner loop starts at $t = \|a_k\| / L$ and contracts $t \leftarrow \xi t$ ($\xi \in (0, 1)$) until the local displacement $s = y - x_k$ satisfies the smoothness-dominance acceptance test:

$$
-\langle a_k, s \rangle \ge L\|s\|^2
$$

This criterion requires neither objective evaluations nor gradients at trial points. Via an endpoint-subgradient analysis independent of Theorem 3.1, Algorithm 2 achieves $\mathcal{O}(1/(K+1))$ last-iterate convergence on smooth convex objectives (assuming bounded distance to $\mathcal{X}_\star$ along accepted iterates) and automatically adapts to $\mu$-strong convexity with linear rate $(1 + \xi^2 \mu / L)^{-K} \Delta_0$. On the benchmark side, the paper proves $\mathcal{O}(1/\sqrt{K})$ averaged-iterate convergence for nonsmooth convex objectives under the Polyak radius $t_k = (f(x_k) - f_\star)/\|g_k\|$ (Theorems 3.4–3.5, improving to $\mathcal{O}(1/K)$ when $\nabla f(x_\star)=0$ in the smooth case), and matches the exact contraction factor $((L-\mu)/(L+\mu))^{2K}$ of optimally tuned ProjGD using the distance-based radius $t_k = \frac{2\sqrt{\mu L}}{L+\mu}\|x_k - x_\star\|$ (Theorem 3.7). Appendices D and F extend the theory to $(L_0, L_1)$-smoothness, nonconvex stationarity, projected-PŁ objectives, and stochastic optimization.

### Loss & Training
As a general first-order constrained optimization framework, BroxGD directly minimizes $\min_{x \in \mathcal{X}} f(x)$ without surrogate penalties. For constraint sets formed by intersecting an affine subspace with convex inequalities—such as correlation matrices $\mathcal{E}_n = \{X = X^\top \succeq 0 : \operatorname{diag}(X) = \mathbf{1}\}$—Proposition C.1 shows that the closed-form affine-ball step $X^+ = X - t H / \|H\|_F$ (where $H$ zeroes out the diagonal of $\nabla f(X)$) is the exact BroxGD update whenever a cheap Cholesky factorization certifies positive definiteness, bypassing iterative projections.

## Key Experimental Results

### Main Results
Section 4 and Appendix G.3 evaluate weighted quadratic losses over correlation matrices $\mathcal{E}_n$ at orders $n \in \{128, 256, 512\}$ (10 seeds per size, 3 timing repeats), comparing fixed-horizon BroxGD ($R = \sqrt{n(n-1)}$, $K_{\mathrm{rad}} = 2000n/128$) against Higham/Dykstra-based ProjGD, Barzilai–Borwein ProjGD-BB, and a projection-free Feasibility GD control (halving stepsize from $1/L$ until Cholesky succeeds). Median wall-clock times (ms) to reach $10^{-2}$ relative objective error are reported below:

| Matrix order $n$ | BroxGD (ms) | BroxGD small (ms) | ProjGD ($\tau=10^{-10}$) | ProjGD-BB ($\tau=10^{-10}$) | ProjGD loose ($\tau=10^{-4}$) | ProjGD-BB loose ($\tau=10^{-4}$) | Feasibility GD (ms) |
|------------------|-------------|-------------------|--------------------------|-----------------------------|-------------------------------|----------------------------------|---------------------|
| 128 | 1.30 | 2.82 | 7.75 | 7.77 | 2.48 | 2.48 | 0.62 |
| 256 | 5.82 | 12.96 | 35.97 | 35.55 | 11.57 | 11.27 | 3.57* (9/10) |
| 512 | 26.93 | 61.22 | 191.50 | 189.72 | 60.65 | 59.30 | 18.08 |

BroxGD outperforms both projected baselines on all 30 instances, achieving median paired speedups of $6.0\times$, $6.2\times$, and $7.0\times$ under accurate projections ($\tau=10^{-10}$), and $1.9\times$, $2.0\times$, and $2.2\times$ even under loose projections ($\tau=10^{-4}$). At the initial iterate, a single projection costs roughly $50\times$ (accurate) and $14\times$ (loose) as much as one local solve. In contrast, an SDP-based global LMO for Frank–Wolfe at $n=128$ takes $34.5\text{–}41.1$ seconds for its very first update alone, leaving relative error at $0.298\text{–}0.374$.

### Ablation Study
Appendix G.2 conducts a held-out confirmation study across five synthetic application families (ranking/transport, PSD covariance, occupancy measures, low-rank matrices, and structured labels; 5 seeds per configuration, target relative error $10^{-4}$), reporting median paired speedups of BroxGD-BT (baseline time / BroxGD-BT time; values $>1$ favor BroxGD-BT):

| Family / Size | vs ProjGD | vs ProjGD-BB | vs FW | vs Away-step FW | Note |
|---------------|-----------|--------------|-------|-----------------|------|
| Ranking/transport 12 | 0.16 (5/5) | 0.42 (5/5) | 5.61 (5/5) | 9.55 (5/5) | Interior optimum; beats FW, slower than projection |
| Ranking/transport 24 fair | 0.16 (5/5) | 0.66 (5/5) | 289.98 (1/5) | 263.26 (5/5) | Fairness equality makes global LP FW costly |
| Occupancy measures 64 | 0.16 (5/5) | 3.30 (5/5) | — (0/5) | 17.50 (5/5) | Faster than Away-FW and ProjGD-BB |
| Low-rank matrices 64 | 0.66 (5/5) | 0.50 (5/5) | 282.90 (5/5) | 921.61 (5/5) | Interior nuclear-norm ball; nearly 1000x faster than Away-FW |
| Structured labels 8 (boundary) | <0.01 (5/5) | <0.01 (5/5) | — (0/5) | <0.01 (5/5) | Active boundary forces costly inner projections |

A radius-search ablation (Table 6) further shows that gentler backtracking contraction ($\xi = 0.9$ vs. $0.5$) speeds up interior affine problems (ranking, occupancy) by $1.75\text{–}1.79\times$, but slows down active-boundary problems (PSD, structured labels) by $3.7\text{–}3.8\times$ due to excessive trial solves; bisection refinement reduces accepted outer steps without improving total runtime.

### Key Findings
- Outer iteration counts do not automatically translate into wall-clock speed: on explicit simplex products where projection is cheap (Table 2), ProjGD hits $10^{-6}$ relative error in $1.12$ ms, whereas BroxGD-BT needs only 58 accepted steps yet performs 357 local solves and 9,682 inner projections, taking $216.79$ ms.
- BroxGD's practical wall-clock advantage emerges in low-to-moderate accuracy regimes where global projection is expensive while local affine steps remain feasible under cheap checks (e.g., correlation matrices at $10^{-2}$ error); at $10^{-4}$ accuracy, fixed-radius BroxGD plateaus or hits boundary events on all 30 correlation instances, whereas projected methods reliably reach $10^{-6}$.
- In 2D strongly convex tests (Table 9), geometric radius schedules are sensitive to the decay factor $r$: too small causes premature stalling and too large induces oscillation, while well-tuned $r \in [0.85, 0.90]$ closely tracks the idealized distance-based rule.

## Highlights & Insights
- Framing BroxGD alongside ProjGD inside a single forward-backward splitting paradigm cleanly exposes the duality between soft quadratic regularization (prox) and hard trust-region constraints (brox). This unified viewpoint recovers unconstrained GD as a special case and offers a principled theoretical lens for modern LMO-based deep learning optimizers like Muon, Scion, and Gluon.
- The radius-backtracking procedure (Algorithm 2) verifies step acceptance solely via $-\langle a_k, s \rangle \ge L\|s\|^2$ using the current gradient and local displacement, avoiding extra function or gradient evaluations while automatically achieving linear convergence under strong convexity without knowing $\mu$.
- The empirical evaluation is unusually candid and well-controlled: alongside clear wins on correlation matrices ($6\text{–}7\times$ over accurate ProjGD) and interior problems (up to $921\times$ over Away-step FW), the authors explicitly include unfavorable regimes and strong controls (explicit simplices, active boundaries, Feasibility GD) to delineate where local solves actually pay off.

## Limitations & Future Work
- Solving the local intersection subproblem $\mathcal{X} \cap \mathbb{B}(x_k, t_k)$ can become more expensive than a single global projection or global LMO when iterates encounter active boundaries; designing specialized, certified local solvers for structured sets remains an open computational challenge.
- While backtracking is proved to terminate finitely at each iteration, a uniform bound on total trial oracle calls is not yet established; additionally, the nonconvex stationarity and projected-PŁ guarantees currently rely on projection-dependent radii rather than purely projection-free rules.
- All experiments are synthetic quadratic or Huber benchmarks; evaluating damped local LMO updates on real-world large-scale machine learning or neural network training workloads remains future work.

## Related Work & Insights
- **vs Projected Gradient Descent (ProjGD)**: ProjGD imposes a soft quadratic movement penalty requiring a global projection onto $\mathcal{X}$; BroxGD replaces it with a hard local ball constraint, matching ProjGD's diameter-free convergence rates across convex and strongly convex regimes without projections, though per-step local solves can be costlier when projection is cheap or boundaries are active.
- **vs Frank–Wolfe (FW) & Away-step FW**: Classical FW relies on a global LMO, restricting it to compact domains with diameter-dependent $\mathcal{O}(L\mathcal{D}_{\mathcal{X}}^2/K)$ rates and no general linear convergence under strong convexity alone or direct nonsmooth subgradient support; BroxGD localizes the LMO to a ball, handling unbounded domains and nonsmooth objectives cleanly at the price of a potentially harder intersection subproblem.
- **vs Ferris & Zavriev (1996) / Garber & Hazan (2016) LLOO**: Ferris and Zavriev studied exact local linear subproblems with function-value Armijo searches for asymptotic convergence, while Garber and Hazan formalized relaxed local linear oracles ($\rho \ge 1$) with polytope implementations. This paper derives BroxGD independently from the broximal viewpoint, establishes comprehensive non-asymptotic guarantees (including function-free backtracking and generalized smoothness), and proves via Proposition B.1 that relaxed LLOO axioms cannot recover BroxGD's one-step squared-distance contraction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean, theoretically unified broximal forward-backward counterpart to ProjGD that bridges projection-based and projection-free optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Although primarily a theory paper, the appendix delivers nearly 2,000 well-controlled synthetic runs with candid negative controls, lacking only large-scale real-data evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, well-organized summary tables, transparent positioning relative to prior local-LMO literature, and honest scope caveats.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational diameter-free framework for projection-free optimization with direct conceptual relevance to emerging LMO-based deep learning optimizers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)
- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[CVPR 2025\] Stop Walking in Circles! Bailing Out Early in Projected Gradient Descent](../../CVPR2025/optimization/stop_walking_in_circles_bailing_out_early_in_projected_gradient_descent.md)
- [\[ICLR 2026\] Corner Gradient Descent](../../ICLR2026/optimization/corner_gradient_descent.md)
- [\[ICLR 2027\] PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold](plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_.md)

</div>

<!-- RELATED:END -->
