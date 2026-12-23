---
title: >-
  [Paper Note] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives
description: >-
  [ICLR 2027][Optimization & Theory][Stochastic Rounding] Analyzes hitting time and optimization error of stochastic-rounding gradient descent on fixed-point grids for quadratic objectives, proving eigenbasis- and minimizer-location-driven exponential-to-logarithmic separations.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Stochastic Rounding
  - Fixed-Point Grid
  - Gradient Descent
  - Hitting Time
date: 2026-12-19
content_hash: 0e0b15112d44c143
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/) for clean math rendering, diagrams, and cross-venue search.

# On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives

**Conference**: ICLR 2027  
**arXiv**: [2612.06845](https://arxiv.org/abs/2612.06845)  
**OpenReview**: [https://openreview.net/forum?id=G7oo8Xl4y4](https://openreview.net/forum?id=G7oo8Xl4y4)  
**Area**: Optimization & Theory  
**Keywords**: stochastic rounding, fixed-point grid, gradient descent, hitting time, optimization error  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/](https://en.papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/)  

## TL;DR
This paper models stochastic-rounding gradient descent (SR-GD) on fixed-point grids for quadratic objectives as a discrete Markov chain and proves tight bounds on its hitting time and optimization error, showing that convergence is no longer governed solely by the Hessian spectrum and can jump from $O(\log d)$ to $e^{\Omega(d)}$ due to eigenbasis rotation or the sub-grid location of the minimizer.

## Background & Motivation
Over the continuous reals, gradient descent (GD) on strongly convex smooth quadratics is completely characterized by the Hessian spectrum: the distance to the optimum contracts linearly at a rate determined by the condition number, while the ambient dimension $d$ enters only indirectly through the condition number, smoothness constant, and initial distance. In low-precision training, however, iterates are restricted to a discrete grid with spacing $\Delta$. Once gradient updates shrink below $\Delta/2$, round-to-nearest annihilates them and stalls optimization far from the minimizer. Stochastic rounding (SR) eliminates this bias by rounding up or down with probabilities inversely proportional to the distance to the two adjacent grid points, making SR the standard mechanism in low-precision training regimes such as fixed-point, FP8, and NVFP4 training.

Existing theoretical analyses of SR-based optimizers (e.g., Li et al., 2017; Li and De Sa, 2019; Xia et al., 2024, 2025; Liu et al., 2025; Ozkara et al., 2025) typically treat rounding as an additive perturbation to exact updates and derive upper bounds on expected optimization error—usually adding a dimension-dependent floor such as $O(\Delta\sqrt{d})$ or $O(\Delta^2 d)$. Upper bounds alone leave three fundamental questions unresolved: whether these dimension-dependent error terms are actually attained, how many iterations are needed to reach a grid minimizer, and whether the Hessian spectrum still dictates convergence speed. Prior literature offers no matching lower bounds that separate rapid convergence from persistent high-error stagnation on fixed-point grids.

To answer these questions cleanly, the authors study the simplest exact setting—GD with stochastic rounding on convex quadratic objectives over a fixed-point grid (SR-GD)—and analyze the iterates directly as a Markov chain rather than bounding rounding as generic noise. **Core idea: characterize the hitting time and optimization error of SR-GD through two competing discrete mechanisms—off-diagonal error repulsion that drives Hamming distance to $\Omega(d)$ and weighted $\ell_1$ potential contraction under $\||\mathbf{J}|\|_2 < 1$—revealing sharp eigenbasis, rank, and minimizer-location phase transitions.**

## Method

### Overall Architecture
The paper studies convex quadratic objectives $f(\mathbf{w}) = \frac{1}{2}(\mathbf{w}-\mathbf{w}^\star)^\top \mathbf{A}(\mathbf{w}-\mathbf{w}^\star)$ with $\mathbf{A} \succeq \mathbf{0}$ and $\lambda_{\max}(\mathbf{A}) > 0$, optimized over a uniform fixed-point grid $\mathcal{W} = \mathcal{G}^d \subset [-M\Delta, M\Delta]^d$ with spacing $\Delta$. Using a fixed step size $\eta = S / \lambda_{\max}(\mathbf{A})$ for $S \in (0,1)$, each SR-GD step clips to $[-M\Delta, M\Delta]$ and applies coordinatewise independent stochastic rounding:

$$\mathbf{w}^{(t+1)} = \mathrm{SR}\!\left(\mathbf{w}^\star + \mathbf{J}(\mathbf{w}^{(t)} - \mathbf{w}^\star)\right), \qquad \mathbf{J} \triangleq \mathbf{I}_d - \eta \mathbf{A}$$

Let $\mathcal{M} = \arg\min_{\mathbf{w} \in \mathcal{W}} f(\mathbf{w})$ be the set of grid minimizers and $f^\star_{\mathcal{W}}$ the minimum grid objective. The analysis tracks three linked quantities: the Hamming distance $h^{(t)} = \min_{\mathbf{v} \in \mathcal{M}} \|\mathbf{w}^{(t)} - \mathbf{v}\|_0$, the hitting time $\tau_{\mathcal{M}} = \inf\{t \ge 0 : h^{(t)} = 0\}$, and the optimization error $f(\mathbf{w}^{(t)}) - f^\star_{\mathcal{W}}$. The theory is organized into four pillars—exponential repulsion for generic eigenbases, logarithmic contraction via potential functions, error-distance decoupling for low-rank Hessians, and off-grid minimizer effects—with every general theorem instantiated on Gaussian least squares $\mathbf{A} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$.

### Key Designs

**1. Off-diagonal error repulsion: how rotating the eigenbasis triggers exponential hitting times and persistent error**

Whereas continuous GD contracts at a basis-invariant rate governed by $\kappa(\mathbf{A})$, coordinatewise SR breaks rotational invariance. For an on-grid interior minimizer $\mathbf{w}^\star \in \mathcal{W}^\circ$, any coordinate that is already exact ($z_i = w_i - w_i^\star = 0$) receives a nonzero drift from the off-diagonal matrix $\mathbf{K} \triangleq \mathbf{J} - \operatorname{diag}(\mathbf{J})$ and flips away from $w_i^\star$ with probability $\min\{1, |(\mathbf{K}\mathbf{z})_i|/\Delta\}$. Whenever $\mathbf{K}$ spreads sparse errors across many coordinates—specifically $\|\mathbf{K}\mathbf{z}\|_1 \ge m\|\mathbf{z}\|_2$ for all $1 \le \|\mathbf{z}\|_0 \le r$—Proposition 3 establishes a one-step repulsion lower bound on the expected Hamming distance:

$$\bar{h}(\mathbf{w}) \triangleq \mathbb{E}\!\left[\|\mathbf{w}^{(1)} - \mathbf{w}^\star\|_0 \mid \mathbf{A}, \mathbf{w}^{(0)} = \mathbf{w}\right] \ge 4\sqrt{k \min\{\|\mathbf{w}-\mathbf{w}^\star\|_0, k\}}$$

with $k = \rho \min\{m^2, r\}$. For a Hessian with eigenvalues in $[a,b]$, eigenvalue variance $\Omega(1)$, and a Haar-random eigenbasis, this condition holds with $m = \Theta(\sqrt{d})$ and $r = \Theta(d)$, giving $k = \Theta(d)$. Because coordinates round independently given the current iterate, Chernoff and union bounds yield Theorem 1: even from a single-coordinate perturbation ($h^{(0)}=1$), the Hamming distance blows up to $\Omega(d)$ within $O(\log\log d)$ steps and stays there for $e^{\Omega(d)}$ iterations. Via the restricted-eigenvalue bound $f(\mathbf{w}) \ge \frac{\Delta^2}{2}\lambda_{\min}(\mathbf{A}; \mathcal{W}-\mathbf{w}^\star)h(\mathbf{w})$, the optimization error actually climbs from $O(\Delta^2)$ to $\Omega(\Delta^2 d)$ and remains there, proving that the $O(\Delta^2 d)$ upper bound of Li and De Sa (2019) is tight up to constants over this horizon. Theorem 2 supplies a matching $e^{O(d)}$ upper bound for any bounded-condition-number Hessian. Applied to Gaussian least squares with $\Omega(d) \le n \le o(d^2)$ (Theorem 4), the same mechanism gives $\tau_{\mathcal{M}} > e^{\Omega(\min\{d, d^2/n\})}$, yielding an $e^{\Omega(\sqrt{d})}$ hitting time at $n = \lceil d^{3/2}\rceil$ even though $\kappa(\mathbf{A}) = 1 + O(d^{-1/4})$. Appendix G further extends this repulsion argument to locally quadratic and non-quadratic objectives with separable penalties such as Cauchy losses.

**2. Multiplicative potential drift: the basis-dependent $\||\mathbf{J}|\|_2 < 1$ criterion and Gaussian sample-size regimes**

To characterize when SR-GD matches the speed of continuous GD, the paper uses multiplicative drift analysis (Proposition 5): if a potential $\psi: \mathcal{W} \to [0,\infty)$ vanishes only at $\mathbf{w}^\star$, satisfies $\psi(\mathbf{w}) \ge 1$ elsewhere with $\psi(\mathbf{w}) = O(d)$, and contracts in expectation by a dimension-independent factor $q \in (0,1)$ per step, then Markov's inequality yields $\Pr(\tau_{\mathcal{M}} > t \mid \mathbf{w}^{(0)}) \le \psi(\mathbf{w}^{(0)}) q^t$ and hence an $O(\log d)$ hitting time with high probability.

The central sufficient condition is $\||\mathbf{J}|\|_2 < 1$, where $|\mathbf{J}|$ takes entrywise absolute values; this guarantees contraction of a weighted $\ell_1$ potential $\langle \mathbf{y}, |\mathbf{w}-\mathbf{w}^\star| \rangle / \Delta$. Unlike GD's basis-invariant condition $\|\mathbf{J}\|_2 < 1$, $\||\mathbf{J}|\|_2$ depends sharply on the eigenbasis: a diagonal Hessian with spectrum in $[a,b]$ has $\||\mathbf{J}|\|_2 \le 1 - Sa/b$ and hits in $O(\log d)$ steps, whereas a Haar-random rotation of the same spectrum gives $\||\mathbf{J}|\|_2 = \Theta(\sqrt{d})$ and $e^{\Omega(d)}$ hitting time. The framework also covers diagonally dominant Hessians, Hessians with nonpositive off-diagonals ($|\mathbf{J}| = \mathbf{J}$), near-diagonal Hessians ($\sqrt{d}\|\mathbf{J} - \operatorname{diag}(\mathbf{J})\|_2 = O(1)$), and constant-block-size block-diagonal Hessians (using exponential-moment potentials for the last two). Theorem 6 establishes a matching universal lower bound of $\Omega(\log d)$ whenever $h^{(0)} = \Omega(d)$ and $\mathbf{w}^\star$ is the unique grid minimizer. For Gaussian least squares (Theorem 7), combining contraction with Theorem 4 maps out three sharp sample-size regimes: $e^{\Omega(d)}$ at $n = \Theta(d)$, polynomial $d^{\Theta(1)}$ at $n = \Theta(d^2 / \log d)$, and optimal $\Theta(\log d)$ once $n = \Omega(d^2 / \log\log d)$.

**3. Low-rank Hessian decoupling: exponential separation between optimization error and hitting time**

In full-rank well-conditioned settings, a large Hamming distance forces a large optimization error because $\lambda_{\min}(\mathbf{A}; \mathcal{W}-\mathbf{w}^\star) = \Omega(1)$. Theorem 8 shows that this link breaks down for rank-deficient Hessians of rank $r = o(d)$ with Haar-random eigenbasis and nonzero eigenvalues of order $d/r$ (keeping the average eigenvalue $d^{-1}\operatorname{tr}(\mathbf{A}) = \Theta(1)$). Even though $\mathbf{w}^\star$ remains the unique grid minimizer almost surely, the restricted eigenvalue on the grid collapses to $O(r/d)$.

Consequently, from a dense initialization with $h^{(0)} = \Omega(d)$, SR-GD drives the optimization error down to $O(\Delta^2 r) = o(\Delta^2 d)$ within $t_\star = O(\log(d/r))$ iterations, while the Hamming distance stays above $h^{(0)}/2 = \Omega(d)$ for $T = (d/r)^{1-\epsilon}$ iterations with probability $1 - o(1)$. Corollary 9 specializes this to underdetermined Gaussian least squares ($n = o(d)$), proving that the objective reaches $O(\Delta^2 n)$ exponentially faster than the iterate approaches $\mathbf{w}^\star$ in Hamming or Euclidean distance.

**4. Off-grid minimizer analysis: loss of absorbency and location-induced logarithmic-to-exponential transitions**

When the continuous minimizer $\mathbf{w}^\star$ lies off the grid, grid minimizers need not be unique and interior minimizers $\mathbf{v} \in \mathcal{W}^\circ$ are no longer absorbing whenever $\mathbf{A}(\mathbf{v}-\mathbf{w}^\star) \neq \mathbf{0}$, since the nonzero gradient causes SR to kick iterates back off $\mathbf{v}$. Theorem 10 and Proposition 11 show that the $e^{\Omega(d)}$ lower bound for Haar-random eigenbases survives as long as every grid minimizer has at most a small constant fraction $\theta \in (0, 1/8)$ of coordinates on the grid boundary, though a large Hamming distance alone no longer guarantees a large optimization error unless $\mathbf{w}^\star$ lies close to the grid.

Crucially, the logarithmic upper bound does not survive arbitrary sub-grid shifts. For any $\mathbf{A}$ satisfying $\|\mathbf{A} - \mathbf{I}_d\|_\infty \le C < 1/3$ (including $\mathbf{A} = \mathbf{I}_d$), with unique grid minimizer $\mathbf{0}$ and fixed initializer $\mathbf{w}^{(0)} = \Delta\mathbf{1}$, Theorem 12 proves a stark dichotomy driven solely by the location of $\mathbf{w}^\star$: if $\mathbf{w}^\star = \varepsilon\Delta\mathbf{1}$ with $0 \le \varepsilon \le 1/(8d)$, the $\ell_1$ potential still contracts and $\tau_{\mathcal{M}} = O(\log d)$; if instead $\mathbf{w}^\star = \Delta\mathbf{1}/4$, each coordinate near $\mathbf{0}$ rounds away from $\mathbf{0}$ with constant probability, trapping $h^{(t)} = \Omega(d)$ and $f(\mathbf{w}^{(t)}) - f^\star_{\mathcal{W}} = \Omega(\Delta^2 d)$ for $e^{cd}$ iterations and yielding a tight $e^{\Theta(d)}$ hitting time. Unlike the on-grid case, this repulsion stems purely from persistent rounding noise at the grid minimizer rather than off-diagonal coupling.

## Key Experimental Results

### Main Results
Appendix H validates all four theoretical regimes on an 8-bit fixed-point grid ($M=127, \Delta=4/127, S=0.8, T=2^{16}$, 960 trajectories per setting; Sections H.2–H.6):

| Setting | Core Setup ($T=2^{16}$, 960 runs) | Hitting Time / Hit Rate | Hamming Distance & Optimization Error | Theory |
|---|---|---|---|---|
| Fixed-spectrum quadratic (eigenbasis) | Eigenvalues $\{1,4\}$ (half each), sparse start $\Delta\mathbf{e}_1$ | Diagonal median $\tau=1$; Haar grows from $\approx 9$ ($d=16$) to $\approx 6{,}300$ ($d=64$), $>T$ for $d>64$ | At $d=1024$, $\ge 950/960$ Haar runs keep $h^{(t)} \ge 0.13d$ and error $\ge 0.1\Delta^2 d$ for all $32 \le t \le T$ | Theorems 1, 2 & Prop. 5 |
| Gaussian least squares (sample regimes) | $\mathbf{A}=\mathbf{X}^\top\mathbf{X}/n$, dense start $\Delta\mathbf{1}$ | Median $\tau > T$ for $n=4d$ ($d\ge 128$) and $n=\lceil d^{3/2}\rceil$ ($d=1024$); $13 \to 33$ for $n=\lceil d^2/\log d\rceil$; $7$–$10$ for $n \ge \lceil d^2/\log\log d\rceil$ | Sparse start with $n=4d$ at $d=1024$: 1st percentile stays $h^{(t)} \ge 0.07d$, error $\ge 0.03\Delta^2 d$ | Theorems 4, 6 & 7 |
| Rank-deficient quadratic (decoupling) | $d=1024, r=32$, dense start $\Delta\mathbf{1}$ | 0/960 runs hit the grid minimizer by $T$ | All 960 runs reach error $<0.332\Delta^2 r$ (Haar) or $<0.124\Delta^2 r$ (Gaussian) within 64 steps, while keeping $h^{(t)} > 0.728d$ through $T$ | Theorem 8 & Cor. 9 |
| Off-grid minimizer (location shift) | $\mathbf{A}=\mathbf{I}_d, \mathbf{w}^\star=\varepsilon\Delta\mathbf{1}$, dense start $\Delta\mathbf{1}$ | All runs hit within 16 steps for $\varepsilon \in \{0, 1/(8d)\}$ ($d\le 1024$); 0/960 hit for $\varepsilon=1/4$ ($d\ge 64$) | At $d=1024, \varepsilon=1/4$, all runs stay $h^{(t)} \ge 0.18d$ and error $\ge 0.04\Delta^2 d$ (means $\approx d/4$ and $\Delta^2 d/16$) | Theorem 12 |

### Ablation Study
To test whether these phenomena persist beyond fixed-point grids and quadratic objectives, Appendix H.7–H.10 evaluates bit-width scaling, floating-point formats, smooth non-quadratic/nonconvex losses, and real-data models:

| Stress-Test Axis | Configuration | Key Empirical Metrics | Note |
|---|---|---|---|
| Fixed-point precision $b \in \{4,8,16,32\}$ | Fixed original-unit start $\mathbf{w}^{(0)}=\mathbf{e}_1$, $\Delta_b=2^{3-b}$ | Diagonal median $\tau = 1, 3, 7$ ($b=4,8,16$); Haar reaches $\approx 9{,}800$ at $d=64$ | Dynamics in $\Delta_b$-units are precision-invariant before clipping; at 4-bit, Haar final error exceeds initial error by $>10\times$ |
| Floating-point grids FP8 / FP16 / FP32 | $\mathbf{w}^\star = 1.5\mathbf{1}$, $\mathbf{w}^{(0)}=(0,1.5,\dots,1.5)$ | Diagonal median $\tau \approx 2, 5, 11$; Haar rises to $\approx 2^{13}$ at $d=64$; $u_f/4$ shift on $\mathbf{A}=\mathbf{I}_d$ yields 0 hits at $d=64$ | Near $\mathbf{w}^\star$, floating-point behaves as a fixed-point grid of spacing $u_f$; at $d=1024$, FP8 error stalls at $\approx 3$ (init $2.8$) vs. $2.81\times 10^{-12}$ for FP32 |
| Smooth non-quadratic / nonconvex | Logistic ($\lambda \in \{0, 1/4\}$) and nonconvex Cauchy ($\lambda=1/4$) | Identity basis median $\tau \in [2^5, 2^6]$ vs. Haar $2^{11}$–$2^{13}$ ($d=64$); $\Delta\mathbf{1}/4$ shift at $d=32$ jumps median $\tau$ from $40$–$58$ to $9{,}798$–$13{,}198$ (0 hits at $d=64$) | At $d=1024$, every Haar run keeps $h^{(t)}\ge 0.08d$ and error $\ge 0.08\Delta^2 d$; local Hessian at the minimizer governs dynamics regardless of convexity |
| Real-data models ($\lambda=0.1$) | Gisette logistic ($d=5000$), MNIST Softmax ($d=7850$), 2-layer MLP ($d=6370$) | Original grid: 0/960 hits from dense/uniform starts (Gisette sparse start spreads to $\approx 375$ coords); Hessian-aligned grid: 960/960 hits (Gisette dense median $\approx 1.8\times 10^4$) | Translating the aligned grid by $\Delta/1024$ per coordinate drops hits to 444–453/960 (Gisette) and 518–546/960 (MNIST Softmax) |

### Key Findings
- **Eigenbasis alignment separates exponential stagnation from logarithmic convergence**: Even with an identical spectrum—or a condition number approaching $1$ as in Gaussian least squares with $n = \lceil d^{3/2}\rceil$—misalignment between the Hessian eigenbasis and coordinate axes causes off-diagonal error proliferation and exponential hitting times, whereas rotating the grid to align with the Hessian eigenvectors restores rapid convergence even on Gisette and MNIST.
- **Local grid geometry and local curvature dominate late-stage behavior**: Floating-point formats (FP8/FP16/FP32) exhibit the exact same normalized plateaus once iterates enter the constant-ULP neighborhood of $\mathbf{w}^\star$, and strongly convex logistic vs. nonconvex Cauchy objectives with matching local Hessians ($\lambda=1/4$) behave nearly identically.
- **Off-grid solutions lose absorbency and amplify tiny coordinate shifts**: At $\varepsilon = 1/(8d)$, all trajectories visit $\mathbf{0}$ within 16 steps yet only $\approx e^{-1/8} \approx 88\%$ reside at $\mathbf{0}$ at late times because $\mathbf{0}$ is non-absorbing; once $d\varepsilon$ becomes large (such as $\varepsilon=1/4$ or even $\varepsilon=1/1024$ in $d \ge 5000$ on real data), hitting rates collapse sharply.

## Highlights & Insights
- **Moving beyond additive-perturbation upper bounds via discrete Markov chain lower bounds**: Prior low-precision convergence proofs treated SR as generic bounded noise and could not tell whether $O(\Delta^2 d)$ error floors were artifacts of loose analysis. By tracking coordinatewise Hamming-distance birth-and-death dynamics, this work proves that the $O(\Delta^2 d)$ floor is unavoidable for generic eigenbases and spontaneously emerges in $O(\log\log d)$ steps even from a single-coordinate error.
- **Sharp basis-sensitive criterion $\||\mathbf{J}|\|_2 < 1$**: Replacing the rotation-invariant spectral norm $\|\mathbf{J}\|_2$ with the entrywise-absolute spectral norm $\||\mathbf{J}|\|_2$ cleanly captures why coordinatewise rounding destroys rotational invariance and separates diagonal, diagonally dominant, and nonpositive off-diagonal Hessians from Haar-random rotations.
- **Actionable insight for low-precision training algorithms**: The dramatic speedup observed when aligning the parameter grid to the Hessian eigenbasis on Gisette and MNIST provides theoretical backing for rotation-based quantization, orthogonal transforms (such as Hadamard rotations), and preconditioning schemes that reduce the off-diagonal energy of $\mathbf{I} - \eta\mathbf{A}$ during low-precision training.

## Limitations & Future Work
- **Restricted to deterministic full-batch SR-GD on uniform grids**: The main theorems assume exact gradients, fixed step sizes, quadratic (or locally quadratic / separably perturbed) objectives, and uniform fixed-point grids; rigorous lower bounds for mini-batch SGD, momentum, adaptive optimizers such as Adam, and decaying learning-rate schedules remain open.
- **Gap between theoretical and empirical horizons in the low-rank regime**: Theorem 8 proves that Hamming distance stays $\Omega(d)$ for $(d/r)^{1-\epsilon}$ iterations, whereas numerical experiments at $d/r = 32$ show $h^{(t)} > 0.728d$ through $T = 2^{16}$ iterations, indicating room to tighten the low-rank hitting-time lower bound.
- **Diagnostic rather than algorithmic**: While the paper pinpoints eigenbasis misalignment and off-grid rounding noise as the root causes of low-precision error plateaus, it does not propose a practical low-overhead training algorithm (e.g., online orthogonal preconditioning or master-weight mitigation) to overcome them.

## Related Work & Insights
- **vs Li et al. (2017) & Li and De Sa (2019)**: They analyze fixed-point SR-SGD and derive upper bounds with rounding terms of order $\Delta\sqrt{d}$ and $\Delta^2 \kappa_1^2$ ($O(\Delta^2 d)$ for quadratics). This paper proves that $O(\Delta^2 d)$ is constant-factor tight over exponential horizons for generic eigenbases, while simultaneously showing that aligned eigenbases or low-rank Hessians achieve much faster hitting times or smaller errors.
- **vs Xia et al. (2024, 2025)**: They show that floating-point and fixed-point SR-GD preserve continuous-space convergence rates whenever updates are large relative to the grid spacing $\Delta$. This work complements theirs by characterizing the late-stage regime once updates reach the scale of $\Delta$, determining whether iterates hit the grid minimizer or stall at an $\Omega(\Delta^2 d)$ plateau.
- **vs Ozkara et al. (2025) & Liu et al. (2025)**: They derive dimension-dependent upper bounds for SR-Adam and mini-batch SR-SGD in low-precision LLM training. Although studied in a simpler quadratic setting, the eigenbasis-rotation and minimizer-location mechanisms established here offer a crisp explanation for why low-precision training can plateau even under unbiased stochastic rounding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First tight hitting-time and optimization-error lower bounds for fixed-point SR-GD, uncovering sharp eigenbasis- and location-driven logarithmic-to-exponential phase transitions.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Unusually thorough numerical validation for a theory paper (960-run pathwise statistics, confidence intervals, floating-point formats, nonconvex losses, and real-data models), though stochastic optimizers like SGD/Adam are not tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, transparent proof sketches, and well-structured separation between main theorems and comprehensive appendices.
- Value: ⭐⭐⭐⭐⭐ Fills a major theoretical gap in low-precision optimization and directly informs why orthogonal rotations and preconditioning matter in low-precision training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)
- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[AAAI 2027\] The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads](../../AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)

</div>

<!-- RELATED:END -->
