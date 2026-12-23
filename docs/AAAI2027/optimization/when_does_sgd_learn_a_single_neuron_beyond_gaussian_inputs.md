---
title: >-
  [Paper Note] When Does SGD Learn a Single Neuron beyond Gaussian Inputs?
description: >-
  [AAAI 2027][Optimization & Theory][Stochastic gradient descent] Coordinatewise Stein cancellation and trajectory delocalization explain when spherical online SGD retains near-linear sample complexity for single-neuron recovery and when sparsity reverses the learning signal.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Stochastic gradient descent
  - Single neuron
  - Sample complexity
content_hash: 2675a396e655072a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs/) for clean math rendering, diagrams, and cross-venue search.

# When Does SGD Learn a Single Neuron beyond Gaussian Inputs?

**Conference**: AAAI 2027 (acceptance reported by the author, not independently verified)  
**arXiv**: [2612.11027](https://arxiv.org/abs/2612.11027)  
**Area**: Optimization  
**Keywords**: stochastic gradient descent, single neuron, sample complexity, product distributions, zero-bias transform  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs/](https://en.papernotes.org/AAAI2027/optimization/when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs/)  

## TL;DR

Coordinatewise Stein cancellation and trajectory delocalization explain why spherical online stochastic gradient descent (SGD) can recover a spread single-neuron direction at near-linear sample complexity, and how a one-coordinate target can reverse the learning signal even with a smooth monotone activation.

## Background & Motivation

In a single-neuron teacher–student model, predictions depend only on the input projected onto an unknown direction. Even with a known activation and noiseless labels, fitting that direction on the unit sphere is nonconvex. Gaussian inputs simplify the geometry: the current direction is orthogonal to the unit tangent pointing toward the teacher, and the corresponding input projections are independent. Population loss therefore depends only on teacher–student correlation, so one can analyze the drift near random initialization and use the information exponent to characterize how many samples are needed to escape that region.

Independent coordinates do not imply independent projections: the projections can share many input coordinates, and the same correlation can yield different tangential drifts. For a sparse target, its projection may even have only two possible values, no matter how large the dimension becomes. Nor does a spread initialization guarantee that every normalized SGD update will preserve that property. A Gaussian approximation at initialization alone cannot justify a claim about the full learning trajectory.

The paper therefore considers information exponent 1 and asks whether the correlation drift keeps the right sign. **Core Idea: use orthogonality to cancel a common leading term in the non-Gaussian tangential signal, then bound coordinates along the SGD trajectory to determine when the Gaussian rate survives and when target sparsity defeats it.**

## Method

### Overall Architecture

The teacher direction $w^*$ lies on the unit sphere and the activation $\sigma$ is known. Each step receives a fresh independent sample with label $\sigma((w^*)^\top x)$. The algorithm takes one gradient step on the single-sample squared loss and normalizes to unit length; at inference time, the estimated direction $w_T$ gives the scalar prediction $\sigma(w_T^\top x)$. The steps below analyze the same update rather than add training modules: coordinatewise cancellation isolates the tangential signal, trajectory delocalization controls the approximation error, and drift and local curvature yield convergence. For a one-coordinate target, the comparison instead preserves the discreteness of the target projection.

### Key Designs

**1. Coordinatewise cancellation: separate teacher-directed drift from non-Gaussian error**

Let $u=w^\top x$, $v=(w^*)^\top x$, and $\rho=w^\top w^*$. When $|\rho|<1$, $a=(w^*-\rho w)/\sqrt{1-\rho^2}$ is the unit tangent toward the teacher, and $\xi=a^\top x$. The learning signal $S$ is the population expectation of the sample gradient projected onto $a$, not the gradient norm. Write $H(u,v)=(\sigma(u)-\sigma(v))\sigma'(u)$. The zero-bias transform $X^z$ of a centered unit-variance coordinate $X$ satisfies $\mathbb E[Xf(X)]=\mathbb E[f'(X^z)]$. Conditioning on the other coordinates converts each term into partial derivatives with respect to the projections:

$$
S(w,w^*)=\mathbb E[\xi H(u,v)]=-\sqrt{1-\rho^2}\,\mathbb E[\sigma'(u)\sigma'(v)]+E.
$$

The remainder $E$ contains only the differences between partial-derivative expectations with and without the coordinate replacement. After the coordinatewise zero-bias replacement, the common student term evaluated at the unreplaced projections cancels exactly because the tangent is orthogonal to the current weights. The teacher term remains because $a^\top w^*=\sqrt{1-\rho^2}$ and $\partial_v H=-\sigma'(u)\sigma'(v)$. In the one-projection version of Lemma 2, the leading error depends on coordinate third moments. Symmetry removes it, leaving a fourth-moment-controlled remainder. This identity does not require independent non-Gaussian projections.

**2. Trajectory delocalization: collect all normalizations into one controllable scalar**

Analyzing a single weight coordinate directly is difficult because each normalization denominator depends on all coordinates. Lemma 4 multiplies the previous normalization factors into $q_t$. With $g_s$ denoting the sample gradient at step $s$ and $\eta$ the step size,

$$
q_t w_t=w_0-\eta\sum_{s<t}q_s g_s,\qquad q_t=\prod_{s<t}\|w_s-\eta g_s\|_2.
$$

The identity is exact, and $q_s$ is determined before sample $s$ is seen. Freedman's inequality controls the sum of the log normalization factors, keeping $q_t$ within constant bounds for $\eta=c/d$ and $T=C_Td$. The conditional drift for each coordinate is controlled by the magnitudes of that coordinate in the current and target directions. A martingale bound controls the fluctuations, and discrete Grönwall yields a joint bound over coordinates and times. A coordinate is at most a constant times the sum of its initial magnitude, its target magnitude, and $\sqrt{\log(dT/\delta)/d}$. The proof does not depend on the drift's sign: coordinates off the target support can stay spread even when SGD fails to learn the sparse target.

**3. Drift and local convergence: use different guarantees in the two phases**

For a spread target, weighted Lindeberg replacement exchanges the input coordinates for Gaussians one at a time. The first two moments match. The remaining error is weighted by each coordinate's squared projection onto the student–teacher plane, which does not change under a rotation of the orthonormal basis in that plane. Together with the trajectory bound, this gives a comparison uniform in correlation, including at intermediate correlations. For symmetric inputs and a target with only a small fourth norm, one cannot in general Gaussianize the target projection. Instead, the analysis bounds the remainder directly: it uses delocalization off the support and $\|w^*\|_4^4$ on the support. With small skewness, the error from third moments on the support must also fit within the drift margin.

The first-order conditional drift of the correlation is $-\eta\sqrt{1-\rho^2}S$, so a negative signal moves the iterate toward the teacher. The first phase uses a uniformly negative signal and martingale concentration to bound the time to reach a fixed correlation threshold. The second uses local strong convexity of the spherical loss and the strong-growth condition: in the noiseless setting, the stochastic gradient's second moment is controlled by the current loss. This yields geometric contraction, with inward drift in a buffer band limiting the probability of leaving the neighborhood. The two phases belong to the proof of the same SGD update; training does not require knowing the teacher direction or switching optimizers.

**4. Geodesic signal for sparse targets: approximate only the off-support projection**

For Rademacher inputs (independent coordinates equal to $\pm1$ with equal probability) and $w^*=e_1$, the teacher projection $v$ retains its two-point distribution. Only the spread off-support projection is replaced by an independent standard Gaussian $g$. The student projection is then approximated by $\rho v+\sqrt{1-\rho^2}g$, and the tangential projection by $\sqrt{1-\rho^2}v-\rho g$. Substituting these into the signal gives the geodesic signal $S_{\mathrm{geo}}$, which has the same sign as the derivative of the population squared loss parameterized by correlation. In the counterexample, a narrow peak in the activation derivative gives substantial weight to a region of student projections, while both teacher atoms lie in low-slope regions. As a result, the signal turns positive at intermediate correlations: a favorable initial signal does not rule out a repelling band later.

The derivative of a convex activation is nondecreasing and cannot form such a localized peak. Theorem 4 goes beyond that intuition: integration by parts expresses the signal as a quadratic form, and decomposing the convex function into a linear term and a nonnegative mixture of ramps reduces the argument to proving negativity of a kernel. The result relies on the teacher projection having only the two atoms $\pm1$; it does not establish the convex-activation claim for all symmetric product laws.

### Loss & Training

The objective is population half squared error. The algorithm normalizes after each single-sample gradient update and does not reuse batches. The main theorem starts from a uniform point on the sphere and takes step size $\eta=c/d$ for sufficiently small constant $c$. The basic assumptions are independent, zero-mean, unit-variance, uniformly bounded coordinates. The activation is four times continuously differentiable, with bounded first derivative and decaying second through fourth derivatives. The expected product of activation derivatives must have a strictly positive lower bound over the relevant projection pairs. Pointwise positivity of the derivative suffices but is not necessary. Without label noise, the sample gradient also vanishes at the target, so constant-step training can approach the target rather than stall at a noise floor.

## Key Experimental Results

### Main Results

The table compares theoretical results rather than model accuracies. In Theorem 1 the sample count equals the step count. The high-probability guarantee concerns reaching the neighborhood; the final error is an expectation over subsequent samples, conditional on the successful history up to entry.

| Source | Input, target, and additional conditions | Guarantee and scope |
|---|---|---|
| Theorem 1, Appendix D | Bounded product law; $\sqrt d\,\|w^*\|_\infty\le B$; activation satisfies Assumption 2 | $O(d\alpha_{\min}^{-1}+\kappa d\log(1/\varepsilon))$ steps; neighborhood entry with probability $1-O(d^{-A})$, followed by conditional mean squared direction error at most $\varepsilon$ |
| Theorem 2, Appendix E | Symmetric components; $\|w^*\|_4^4\le c_0$ | Retains the near-linear sample rate without the coordinatewise $B$-spread condition |
| Theorem 3, Appendix E | Target support size at most $k$, fourth-norm condition retained; largest absolute third moment on the support times the activation-curvature envelope $\Lambda_\sigma(K\sqrt k)$ is sufficiently small | Retains the learning conclusion of Theorem 1 without requiring symmetry in every coordinate |
| Proposition 2, Appendix F | Rademacher; $w^*=e_1$; smooth, strictly increasing activation with a narrow derivative peak | $S_{\mathrm{geo}}>0$ on $[0.30,0.76]$; from the specified intermediate-correlation initialization with spread off-support weights, correlation is at most $0.4$ from $O(d)$ steps through step $C_Td$ with probability at least $1-\delta-e^{-\Omega(d)}$ |
| Theorem 4, Appendix G | Same one-coordinate target; nondecreasing convex activation, bounded derivative, and $\sigma(1)>\sigma(-1)$ | $S_{\mathrm{geo}}<0$ on $[0,1)$; the SGD rate of Theorem 1 also requires Assumption 2 |

Under its conditions, Theorem 1 gives the sample upper bound $O(d\,\mathrm{polylog}(d/\varepsilon))$. This matches the near-linear dependence on dimension in the Gaussian case, not necessarily every distribution-dependent constant. Here $\alpha_{\min}$ is the Gaussian tangential drift floor in the escape interval, and $\kappa$ measures the cost of local contraction. Appendix H.3 extends Theorems 1 and 2 to inputs with $p>4$ moments. The near-linear rate survives, but the trajectory bound and failure probability deteriorate as the moment requirement weakens.

### Ablation Study

The paper reports no module ablation. The table excerpts Appendix Table I.1's GELU numerical verification, comparing measured $S(0)$ at $\rho=0$ with the Monte Carlo estimate of $-\mathbb E[\sigma'(g)]c_1^*$, where $c_1^*=\mathbb E[v\sigma(v)]$ is the generalized first Hermite coefficient. The Monte Carlo standard error for fixed directions is approximately $5\times10^{-4}$; it is not an error bar across directions.

| Input distribution | $d$ | Measured $S(0)$ | Prediction | Reported absolute error |
|---|---:|---:|---:|---:|
| Rademacher | 10 | -0.2481 | -0.2507 | 0.0026 |
| Rademacher | 100 | -0.2501 | -0.2504 | 0.0004 |
| Centered exponential | 10 | -0.2580 | -0.2280 | 0.0299 |
| Centered exponential | 100 | -0.2449 | -0.2445 | 0.0003 |
| Unit-variance Student-t5 | 10 | -0.2351 | -0.2500 | 0.0149 |
| Unit-variance Student-t5 | 1000 | -0.2507 | -0.2502 | 0.0005 |

The error column retains the source's precision rather than recomputing from the rounded columns. Section 8 summarizes the higher-dimensional agreement as within 0.5%. For centered exponential inputs at $d=1000$, Table I.1 gives an absolute error of 0.0013 and prediction of -0.2498, a relative error of about 0.52%; the percentage in the main text is best read as approximate.

### Key Findings

- With GELU and a symmetric unit-variance teacher projection, the zero-correlation prediction is exactly $-1/4$. For centered exponential inputs, $c_1^*$ is estimated for the corresponding projection. The additional experiment in Appendix I shows consistency with the skewness correction and remainder bound, but does not isolate the leading coefficient.
- The main text of Proposition 2 gives $c_1^*$ as $0.005$; the interval calculation in Appendix F gives $0.005000143\pm10^{-15}$. Both indicate a small positive coefficient, but the main-text number should not be read as an exact equality.
- Appendix F reports $S_{\mathrm{geo}}(0.64)=0.0078175234773761\pm10^{-16}$ and uses interval arithmetic to cover the full positive-signal band. The finite-dimensional runs in Figure 2 are illustrations, not substitutes for certification or a comparison between activations at equal step size.

## Highlights & Insights

- Coordinatewise cancellation and Gaussian approximation serve different purposes: the former is an exact identity in any dimension, while the latter needs small coordinate influence. Even when the full joint distribution is hard to approximate, the scalar driving optimization may still be tractable.
- Exact linearization of the spherical normalization shifts the proof from tracking every denominator individually to controlling their cumulative product. Since the trajectory bound does not assume optimization succeeds, it supports proofs of both recovery and decreasing correlation.
- Spread can be measured at different scales. If a target is uniform over $k$ coordinates, then $\|w^*\|_4^4=1/k$. Under Theorem 2, $k$ need only exceed an activation- and input-dependent threshold; it need not grow with dimension.

## Limitations & Future Work

- The analysis applies to one bias-free neuron with a known activation and primarily to a realizable task of information exponent 1. Independent additive label noise is treated in Appendix H.1, but the noiseless constant-step convergence guarantee does not carry over directly.
- The signal-sign conclusion of Theorem 4 includes ReLU; the online SGD rate still requires smoothness. Extending the result to general symmetric product laws and sparse targets is Conjecture 1, not a theorem of this paper.
- Higher information exponents require maintaining delocalization over a longer horizon, where the current Grönwall amplification does not establish the needed rate. Whether the same rate can survive with four or fewer moments is also unresolved by the heavy-tail proof.

## Related Work & Insights

- **vs Ben Arous, Gheissari, and Jagannath (2021)**: The Gaussian analysis uses the information exponent to characterize the sample threshold for online SGD. This paper fixes the exponent that makes escape from near-zero correlation easiest and asks when non-Gaussian coordinates preserve that order of sample complexity.
- **vs Bruna, Pillaud-Vivien, and Zweig (2023)**: The earlier non-Gaussian comparison controls spread on both sides, and its spherical SGD argument relies on a trajectory incoherence conjecture. This paper proves a trajectory bound over the linear horizon needed for information exponent 1 and uses symmetry to cover targets with small fourth norm.
- **vs Gheissari and Jagannath (2026)**: Their work studies ordinary differential equation scaling limits for unconstrained online SGD with delocalized initialization and target. This paper controls the finite-time trajectory of the spherical update and separately bounds coordinates outside the target support.

## Rating

- Novelty: 4/5. Connects algebraic cancellation for fixed directions to high-probability trajectory control and identifies a failure boundary for the same update.
- Experimental Thoroughness: 4/5. Tests multiple input laws and separates Monte Carlo estimation from interval certification, without settling the convexity conjecture for general sparse targets.
- Writing Quality: 4/5. Positive and negative results center on the same signal; exact figures require checking the precision differences between main text and appendix.
- Value: 4/5. Gives concrete criteria for when Gaussian equivalence applies to the learning trajectory and when it applies only to part of the projection.
