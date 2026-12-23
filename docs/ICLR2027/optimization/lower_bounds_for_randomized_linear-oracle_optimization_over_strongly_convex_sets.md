---
title: >-
  [Paper Note] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets
description: >-
  [ICLR 2027][Optimization & Theory][Linear Minimization Oracle] Proves an Omega(L diam(S)^2 / (T+1)^2) distributional, constant-probability, and stopping-time lower bound for unrestricted randomized first-order LMO optimization over strongly convex sets.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Frank-Wolfe
  - Linear Minimization Oracle
  - Strongly Convex Sets
  - Randomized Lower Bounds
date: 2026-12-19
content_hash: 4702f3f11c667e99
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/) for clean math rendering, diagrams, and cross-venue search.

# Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets

**Conference**: ICLR 2027  
**arXiv**: [2610.13590](https://arxiv.org/abs/2610.13590)  
**OpenReview**: [https://openreview.net/forum?id=X03jTvF5rH](https://openreview.net/forum?id=X03jTvF5rH)  
**Area**: Optimization  
**Keywords**: Frank-Wolfe, Linear Minimization Oracle, Strongly Convex Sets, Randomized Lower Bounds, Information-Theoretic Complexity  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/](https://en.papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/)  

## TL;DR
This paper closes the gap for unrestricted randomized first-order linear minimization oracle (LMO) methods over strongly convex sets by proving an $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ distributional lower bound, a matching $3/4$-probability bound, and a stopping-time tail bound, while also characterizing the local $2^T$ initialization sensitivity and planar measure-zero eventual slow envelope of exact-line-search Frank-Wolfe trajectories.

## Background & Motivation
When minimizing an $L$-smooth convex objective $f$ over a compact convex set $S$, the Frank-Wolfe (conditional gradient) method replaces expensive Euclidean projections with a linear minimization oracle (LMO), achieving an optimal $O(1/T)$ rate in the general setting. Once both the objective and the feasible set are strongly convex, Garber and Hazan (2015) showed that Frank-Wolfe accelerates to $O(1/T^2)$. Two recent works established matching $T^{-2}$ lower bounds in narrower regimes: Halbey et al. (2026a) constructed $\Omega(1/t^2)$ slow trajectories specifically for exact-line-search and short-step Frank-Wolfe with horizon-dependent initializations, while Grimmer and Liu (2026) gave a single hard instance for LMO-span methods and used an adversarial resisting oracle to prove an $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ lower bound for unrestricted deterministic LMO methods.

Neither result covers unrestricted randomized first-order LMO methods. The core tension lies in the quantifier order: a resisting oracle completes the hidden permutation after observing the query transcript, so applying it per random seed yields a different hard instance for each seed rather than one instance fixed independently of the seed. Conversely, the LMO-span class automatically covers randomized methods on a fixed instance, but it excludes general LMO algorithms that use random coordinate perturbations, preconditioned gradients, or direct geometric probing to return feasible points outside the convex hull of observed atoms. Switching to a fixed prior for Yao's principle removes adversarial resistance, which means a single adaptive query can simultaneously disclose multiple coordinate weights and impose nontrivial lower-bound inequalities on inactive coordinates, breaking one-coordinate-per-query and unconstrained-suffix averaging arguments.

The paper retains the permuted strongly convex sets and common quadratic objective of Grimmer and Liu (2026), but places a uniform permutation prior fixed before the random seed and characterizes the exact conditional posterior after arbitrary adaptive queries. **Core idea: show that every adaptive LMO transcript induces a uniform posterior over a Ferrers-board family of permutations with nested lower bounds, and use its swap-graph outdegree $\Delta_t$ both to lower-bound conditional optimizer variance and to cap the expected one-query decrease at $\mathbb{E}[\Delta_t - \Delta_{t+1} \mid \mathcal{H}_t] \le 6m_t$, yielding $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ expectation, constant-probability, and stopping-time lower bounds for unrestricted randomized methods.**

## Method

### Overall Architecture
The proof follows a four-step information-theoretic pipeline: fix a uniform prior over the permuted strongly convex sets, characterize the exact conditional posterior after adaptive queries as a Ferrers board, derive two complementary estimates on a combinatorial potential $\Delta_t$ (a lower bound on primal gap via conditional variance and a linear upper bound on expected one-step decrease via swap-graph counting), and combine them via Yao's principle and Markov's inequality. The only restriction on the randomized algorithm is universal final feasibility across all instances and seeds; query directions and intermediate evaluation points are unconstrained. Separately, Appendix A.4–A.5 formulates the exact two-dimensional polar dynamics of exact-line-search Frank-Wolfe on the unit disk to quantify initialization sensitivity and measure of eventual slow trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fixed Uniform Permutation Prior<br/>Grimmer-Liu strongly convex family S_pi"] --> B["Exact LMO Posterior & Ferrers Board<br/>active equalities + nested inactive bounds"]
    B --> C["Combinatorial Potential & Variance Bound<br/>Delta_t lower-bounds optimizer variance & gap"]
    B --> D["Swap-Graph One-Step Progress Bound<br/>cross-class edges give E[Delta_t - Delta_{t+1}] <= 6m_t"]
    C --> E["Sum Over T Calls with d=64(T+1)<br/>expectation / 3/4-prob / stopping-time bounds"]
    D --> E
```

### Key Designs

**1. Exact LMO Posterior & Ferrers Board: capturing all information leaked by adaptive numerical queries**

Under a fixed prior, an unrestricted LMO query can disclose several active coordinates at once and imply hidden inequalities from its zero entries, so any proof must track the exact posterior without losing information. For the permuted feasible set $S_\pi = \{x \in \mathbb{R}^d : \frac{1}{2}\|x\|_2^2 + \sum_i w_{\pi(i)}|x_i| \le C^2\}$ with $w_k = C\sqrt{2k}$, the authors use the exact thresholding formula of $\mathtt{LMO}_{S_\pi}(p)$ to show that an observed query-answer pair $(p, z)$ uniquely determines the threshold $\tau = 1/(2C^2\lambda^2)$, the exact rank $\pi(i)$ of every active (nonzero) coordinate, and the lower bound $\pi(i) \ge \lceil\tau p_i^2\rceil$ for every inactive (zero) coordinate; conversely, those equalities and inequalities uniquely reconstruct $z$.

Because all instances share the same known quadratic objective $f(x) = \frac{1}{2}\|x - M\mathbf{1}\|_2^2$, function and gradient evaluations reveal nothing about $\Pi$. By induction over any adaptive transcript $\mathrm{Tr}_t$ (with fixed seed), the induced reduced permutation $\Sigma$ on the $m$ unresolved coordinates remains uniform over the compatible family $\mathcal{F}(\ell) = \{\sigma \in \mathfrak{S}_m : \sigma(i) \ge \ell_i\}$ after sorting rows by increasing compressed lower bounds $\ell_1 \le \cdots \le \ell_m$. Filling rows in reverse order from $m$ down to $1$ always leaves exactly $c_i = i - \ell_i + 1$ available columns for row $i$, which yields the exact count $|\mathcal{F}(\ell)| = \prod_{i=1}^m c_i$ and a uniform reverse-sampling procedure.

**2. Combinatorial Potential & Variance Bound: converting remaining uncertainty into primal suboptimality**

Row-dependent lower bounds $\ell_i$ prevent direct averaging over an unconstrained suffix of ranks as in Grimmer and Liu (2026). Instead, the paper introduces a combinatorial uncertainty statistic matching the degrees of freedom of the Ferrers board:

$$\Delta(\ell) \doteq \sum_{i=1}^m (c_i - 1) = \frac{m(m+1)}{2} - \sum_{i=1}^m \ell_i$$

Initially $\Delta_0 = \binom{d}{2}$, and $\Delta = 0$ when the assignment is uniquely determined. Under the reverse-sampling construction, conditioned on rows $i+1, \dots, m$, the entry $\Sigma(i)$ is uniform on $c_i$ distinct integers, so its variance is at least that of $\{1, \dots, c_i\}$, namely $(c_i^2 - 1)/12$. Applying the law of total variance, Cauchy-Schwarz, and the square-root spacing $|\sqrt{r_a} - \sqrt{r_b}| \ge |a-b|/(2\sqrt{d})$ yields a lower bound on the conditional variance of the constrained optimizer $x_\star^{(\Pi)}$. Combining strong convexity with the fact that all permutations share the same optimal value $f^\star$ converts this into a primal-gap bound for any universally feasible output $\widehat{x}_T$:

$$f(\widehat{x}_T) - f^\star \ge \frac{\rho^2 C^2}{48 d^2} \Delta_T^2$$

Crucially, once the terminal transcript and seed are fixed, both $\widehat{x}_T$ and $f^\star$ are constant across all compatible instances, so this bound holds as an actual per-instance loss rather than merely a conditional expectation.

**3. Swap-Graph One-Step Progress Bound: capping expected information gain at linear $6m$ via two injections**

The technical centerpiece is bounding the expected single-query drop $\mathbb{E}[\Delta - \Delta^+ \mid \mathcal{H}_t]$ despite arbitrary adaptive queries that may reveal multiple ranks simultaneously. The author defines a directed swap graph on $\mathcal{F}(\ell)$: from each compatible permutation $\sigma$, each row $i$, and each smaller permitted column $a \in \{\ell_i, \dots, \sigma(i)-1\}$, swapping columns $a$ and $s = \sigma(i)$ yields another compatible permutation $\sigma'$. Every vertex has exact outdegree $\Delta$, and the edges remaining within the same LMO answer equivalence class have count $\Delta^+$; hence $\mathbb{E}[\Delta - \Delta^+]$ equals the number of directed cross-class edges divided by $|\mathcal{F}(\ell)|$.

Cross-class edges split into two groups, each bounded by an injection into $\mathcal{F}(\ell) \times [m]$. First, for edges whose larger rank is active at either endpoint, mapping $(\sigma, i, a) \mapsto (\sigma', s)$ is injective: if two distinct rows $i, k$ collided at $(\sigma', s)$, the threshold equation $\sum (\tau p_j^2 - r_{\sigma(j)})_+ = 1$ would imply two ratio bounds whose product gives the contradiction $1 < \frac{(r_{a_k}+1)(r_{a_i}+1)}{r_s^2} < 1$, bounding this group by $2m$. Second, for edges where the larger rank is inactive at both endpoints, the LMO answers can differ only if a zero component newly excludes a smaller allowed rank $r_a < \tau_\sigma p_i^2 \le r_{\sigma(i)}$. Splitting on whether $r_a + 1 < \tau_\sigma p_i^2$ leaves at most one non-strict pair per row (at most $m$ total), while for strict pairs the transposition makes row $i$ the unique minimizer of $(r_{\sigma'(j)}+1)/p_j^2$ among nonzero unresolved components, again uniquely recovering $(\sigma, i, a)$ (at most $m$ total). Together these yield:

$$\mathbb{E}[\Delta_t - \Delta_{t+1} \mid \mathcal{H}_t] \le 6 m_t \le 6 d$$

Summing over $T$ queries with $d = 64(T+1)$ keeps $\mathbb{E}[\Delta_T] \ge d^2/8$, which proves the expectation lower bound by Jensen's inequality; applying Markov's inequality to $D_T = \Delta_0 - \Delta_T$ immediately upgrades this to a $3/4$ constant-probability bound and a stopping-time tail bound.

**4. Local Sensitivity and Measure-Zero Analysis of Exact-Line-Search Slow Trajectories (Appendix)**

To clarify how the distributional lower bound complements Halbey et al. (2026a), Appendices A.4–A.5 rewrite exact-line-search Frank-Wolfe for $\min_{\|x\|_2 \le 1}\|x-p\|_2^2$ on the unit disk as an exact 2D polar map $F(r, \theta)$ in residual radius $r$ and orientation cosine $\theta$. Along the slow envelope $s_t = 1 - \frac{4}{3}r_t + c_t r_t^2$ ($1 \le c_t \le 5/2$), the Jacobian converges to a limiting matrix with eigenvalues $1$ and $-2$, meaning transverse perturbations roughly double and flip sign each step. Using an invariant cone for varying Jacobian products, the paper proves $a\,2^T(T+1)^{-C} \le \|\mathcal{J}_T\|_2 \le A\,2^T(T+1)^C$ (roughly one extra bit of initialization accuracy per slow iteration in the linearized model) and a matching nonlinear additive-perturbation bound. Moreover, on the invariant region $W$ the map expands area by a factor exceeding $6/5$, proving that the set $\mathcal{E}$ of initializations satisfying the eventual slow envelope is uncountable yet has two-dimensional Lebesgue measure zero.

### A Worked Example
Appendix C illustrates the posterior board and swap graph for $d=5$ with true permutation $(2,4,1,3,5)$. Two queries with squared entries $(5/2, 9/2, 0, 0, 0)$ and $(3, 0, 0, 2, 0)$ both yield threshold $\tau = 1$: the first discloses $\Pi(1)=2, \Pi(2)=4$ simultaneously, and the second adds the inactive bound $\Pi(4) \ge 2$. The remaining original ranks are $(1,3,5)$; sorting compressed bounds gives physical row order $\iota=(3,5,4)$ and $\ell=(1,1,2)$, leaving four compatible reduced permutations $(1,2,3), (1,3,2), (2,1,3), (3,1,2)$, each with outdegree $\Delta = (1+2+3)-(1+1+2) = 2$ (8 directed swap edges total).

Querying the unit vector $p = e_3$ (reduced row 1) produces three distinct LMO answers depending on $k = \Pi(3) \in \{1,3,5\}$, partitioning the four vertices into three answer classes: $\{(1,2,3), (1,3,2)\}$ ($\Delta^+=1$), $\{(2,1,3)\}$ ($\Delta^+=0$), and $\{(3,1,2)\}$ ($\Delta^+=0$). Under the uniform posterior these outcomes have probabilities $1/2, 1/4, 1/4$, so $\mathbb{E}[\Delta - \Delta^+] = 2 - (\frac{1}{2}\cdot 1 + 0 + 0) = 3/2$. Equivalently, 6 of the 8 directed swap edges cross answer classes, giving $6/4 = 3/2$ and directly confirming the cross-class edge identity.

## Key Experimental Results

### Main Results
This is a purely theoretical optimization paper; its main results compare lower-bound rates, method classes, and probabilistic guarantees across recent strongly-convex-set LMO lower bounds (compiled from Table 1, Theorems 2.7 and 2.9, Corollaries 2.8 and 2.10, and Appendix B):

| Work | Method Class | Randomization Covered | Instance Construction | Error Lower Bound ($T$ Calls) | Probabilistic / Stopping Guarantee |
|------|--------------|-----------------------|-----------------------|-------------------------------|------------------------------------|
| Halbey et al. (2026a) | Exact-line-search / short-step FW | Not an unrestricted-method result | Horizon-dependent initialization | $\Omega(1/T^2)$ | Deterministic finite-horizon trajectory only |
| Grimmer & Liu (2026) (span) | LMO-span subclass | Implicitly yes (per fixed seed) | One fixed ordered instance | $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ | Deterministic on fixed instance |
| Grimmer & Liu (2026) (resisting) | Unrestricted first-order LMO | Deterministic only | Permutation completed from transcript | $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ | Deterministic worst-case only |
| **Ours** | **Unrestricted first-order LMO (universally feasible final output)** | **Yes** | **Uniform prior fixed before seed** | **$\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$** | **$\ge 3/4$ probability bound + stopping-time tail** |

### Ablation Study
Quantitative theoretical analyses in Appendix B and Appendices A.4–A.5 evaluate parameter scaling, tightness against zero-query and Garber-Hazan benchmarks, and slow-trajectory sensitivity:

| Analysis Dimension | Explicit Expression / Value | Theoretical Implication |
|--------------------|-----------------------------|-------------------------|
| Expectation lower-bound constant (Theorem 2.7) | $c = \frac{3+2\sqrt{2}}{6144 \cdot 64^2}$ with $d = 64(T+1)$ | Preserves the diameter-normalized order of Grimmer & Liu (2026) |
| Constant-probability & stopping-time bounds (Thm. 2.9 / Cor. 2.10) | $\mathbb{P}[\text{gap} \ge c_0 L D^2/(T+1)^2] \ge 3/4$, $\mathbb{P}[N > T] \ge 3/4 - \eta$ | Rules out faster high-probability or adaptive-stopping guarantees |
| Curvature-diameter coupling vs. Garber-Hazan | $\alpha D = \Theta(1/d)$, giving $\Theta(L/(\alpha^2(T+1)^4))$ vs. GH dominant $O(L/(\alpha^2(T+1)^2))$ | General Garber-Hazan upper bound is loose on this family |
| Zero-call benchmark $x=0$ to lower-bound ratio | $(L/\alpha^2)g_0 / (cLD^2/(T+1)^2) \to 3456$ as $T \to \infty$ | $T$ oracle calls cannot improve worst-case expected gap by more than a constant factor |
| Slow-trajectory sensitivity & measure (Prop. A.3 / Thm. A.4) | $\log_2 \sigma_T = T + O(\log T)$; $\mathcal{L}^2(\mathcal{E}) = 0$ (uncountable) | ~1 bit/step precision (matching $10^{-300}$ for 1000 steps); zero planar area for eventual slow envelope |

### Key Findings
- **Uniform prior is minimax-optimal on this family (Proposition 2.5)**: Because coordinate permutations act transitively on the $d!$ instances while preserving the common quadratic objective $f(x)=\frac{1}{2}\|x-M\mathbf{1}\|_2^2$, the distributional value under the uniform prior equals the randomized minimax value ($V_{\mathrm{dist}}(\mathrm{Unif}) = V_{\mathrm{rand}}$).
- **Strict separation beyond LMO-span on specified instances (Remark A.2)**: On a public instance $S_{\pi_0}$, a non-span method achieves zero error in a single call $p^\star = \nabla f(x_\star^{(\pi_0)})$, and $d$ coordinate queries recover $\pi$ and output the exact optimizer outside the atom convex hull, proving that removing the span restriction genuinely enlarges the algorithm class.
- **Zero-call benchmark clarifies what the bound rules out**: Returning $0$ without any LMO calls already achieves the same asymptotic order as the lower bound (within a factor of $3456$), so Theorem 2.7 shows that $T$ queries cannot guarantee more than a constant-factor reduction in worst-case expected error on this family.
- **Exponential local instability does not settle finite-horizon hard-set measure**: Although transverse errors along the 2D unit-disk slow trajectory grow as $2^T$ and the eventual slow-envelope set $\mathcal{E}$ has zero area, the inverse map has two angular branches per step ($2^T$ branches of width $2^{-T}$ each), leaving the $\varepsilon \downarrow 0$ limit of the finite-horizon hard-initialization volume $q_\varepsilon(\kappa)$ open.

## Highlights & Insights
- **Replacing entropy with an exact combinatorial potential $\Delta$**: Rather than discretizing real-valued oracle outputs to apply mutual information or Fano's inequality, the paper identifies the exact Ferrers-board posterior and uses its swap-graph outdegree $\Delta(\ell)$ simultaneously as an information-progress potential and a variance proxy, avoiding any logarithmic losses.
- **Two elementary injections tame multi-coordinate adaptive leakage**: Even though one unrestricted query can disclose many active ranks and tighten many inactive bounds, expressing $\mathbb{E}[\Delta - \Delta^+]$ as cross-class swap edges and exploiting monotonicity of the threshold equation yields two clean injections that cap expected progress at $6m$ per call.
- **Constant loss per transcript unlocks high-probability and stopping-time bounds**: Because all instances share the same $f^\star$, the primal gap $f(\widehat{x}_T)-f^\star$ is deterministic given the transcript and seed, turning the conditional variance bound into an actual loss bound and enabling a one-line Markov upgrade to $3/4$ probability and stopping-time tails.
- **Transferable proof pattern**: Modeling adaptive threshold-oracle posteriors as nested partial-order boards and bounding expected potential drop via cross-class swap edges is a clean template for other adaptive query-complexity problems with ranking or thresholding feedback.

## Limitations & Future Work
- **Coupled curvature and diameter**: Inheriting the Grimmer and Liu (2026) family enforces $\alpha \operatorname{diam}(S) = \Theta(1/d)$, making the lower bound $L/(\alpha^2(T+1)^4)$ for fixed $L, \alpha$, whereas Garber and Hazan's (2015) upper bound scales as $L/(\alpha^2(T+1)^2)$; establishing optimal complexity for independently fixed $\alpha$ and $\operatorname{diam}(S)$ remains open.
- **Universal final feasibility requirement**: The theorem requires the returned point to be feasible on every instance and every seed; extending the lower bound to methods that are only feasible in expectation or up to small constraint violation is left open.
- **High-dimensional scaling ($d = 64(T+1)$)**: The construction requires dimension growing linearly with the query budget $T$; whether unrestricted randomized LMO methods can beat $O(1/T^2)$ on fixed low-dimensional strongly convex sets (and whether $q_\varepsilon(\kappa) \to 0$ on the unit disk) remains unresolved.
- **Conservative numerical constant**: The constant $c = (3+2\sqrt{2})/(6144 \cdot 64^2)$ leaves a $3456\times$ gap to the zero-call benchmark; tightening the $d/T$ ratio and injection factors could improve constants, though decoupling $\alpha$ and $D$ requires a new set family.

## Related Work & Insights
- **vs Grimmer & Liu (2026)**: They introduced the permuted strongly convex set family $S_\pi$, proved a fixed-instance lower bound for LMO-span methods, and used a resisting oracle for unrestricted deterministic methods; this paper reuses their geometry and objective but replaces the resisting oracle with a fixed uniform prior, Ferrers-board posterior characterization, and swap-graph counting to cover unrestricted randomized methods with high-probability and stopping-time guarantees.
- **vs Halbey et al. (2026a, 2026b)**: They proved finite-horizon $\Omega(1/t^2)$ lower bounds for exact-line-search and short-step Frank-Wolfe via backward trajectory construction; this paper extends lower bounds to arbitrary randomized LMO methods and independently analyzes their 2D unit-disk dynamics, proving $2^T$ local transverse sensitivity and planar measure zero for the eventual slow envelope without contradicting their finite-horizon result.
- **vs Garber & Hazan (2015)**: They established the $O(\max\{LD^2, L^2/(\alpha^2\mu)\}/(T+2)^2)$ upper bound for Frank-Wolfe on strongly convex objectives and sets; this paper matches the diameter-normalized $T^{-2}$ rate while transparently showing that the curvature term is loose on the coupled family.
- **vs Braun & Pokutta (2015) information-theoretic lower bounds**: Classical feedback-information bounds track mutual information or entropy per query; this paper preserves the per-step expected-progress philosophy while replacing entropy with an exact combinatorial statistic $\Delta$ tailored to continuous threshold oracles.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First $\Omega(1/T^2)$ distributional lower bound for unrestricted randomized first-order LMO methods over strongly convex sets, powered by an original Ferrers-board and swap-graph injection proof.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Purely theoretical with no numerical experiments, but supported by a complete zero-call benchmark comparison, non-span separation examples, a worked swap-graph example, and full proofs of 2D trajectory sensitivity.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, self-contained, and unusually transparent about the curvature-diameter coupling, the gap to Garber-Hazan, and the exact scope of the trajectory sensitivity claims.
- Value: ⭐⭐⭐⭐⭐ Closes a major open gap in projection-free convex optimization complexity and introduces a clean combinatorial posterior-tracking technique applicable to adaptive oracle lower bounds.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Strongly Convex Sets in Riemannian Manifolds](../../ICLR2026/optimization/strongly_convex_sets_in_riemannian_manifolds.md)
- [\[ICML 2026\] Lower Complexity Bounds for Nonconvex-Strongly-Convex Bilevel Optimization with First-Order Oracles](../../ICML2026/optimization/lower_complexity_bounds_for_nonconvex-strongly-convex_bilevel_optimization_with_.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)

</div>

<!-- RELATED:END -->
