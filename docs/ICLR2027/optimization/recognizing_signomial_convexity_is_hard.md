---
title: >-
  [Paper Note] Recognizing Signomial Convexity is Hard
description: >-
  [ICLR 2027][Optimization & Theory][Signomial Optimization] Proves strong NP-hardness for recognizing original, log-coordinate, and log-log convexity of signomials on both compact boxes and globally via gap-preserving exponential reductions.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Signomial Optimization
  - Convexity Recognition
  - Strong NP-Hardness
date: 2026-12-19
content_hash: 771e5cf40454ad07
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/) for clean math rendering, diagrams, and cross-venue search.

# Recognizing Signomial Convexity is Hard

**Conference**: ICLR 2027  
**arXiv**: [2610.01812](https://arxiv.org/abs/2610.01812)  
**OpenReview**: [https://openreview.net/forum?id=WoWPD7sfty](https://openreview.net/forum?id=WoWPD7sfty)  
**Area**: Optimization  
**Keywords**: signomial optimization, convexity recognition, log-log convexity, strong NP-hardness, gap-preserving reduction  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/](https://en.papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/)  

## TL;DR
This paper proves that recognizing all three tractable forms of signomial convexity—original-variable convexity, log-coordinate convexity, and log-log convexity—is strongly NP-hard both on compact box domains and globally over the entire domain.

## Background & Motivation
Signomials are finite linear combinations of generalized monomials with arbitrary real exponents defined on the positive orthant $\mathbb{R}_{++}^n$. Because they represent power laws, reciprocals, fractional roots, and multiplicative interactions parsimoniously while giving exponents direct interpretations as elasticities, signomials serve as a natural model class for scientific equation discovery (capturing 45 of the 100 physics equations in the AI Feynman benchmark) and underpin signomial optimization across communications, aerospace design, chemical engineering, and machine learning. However, general signomial optimization is NP-hard—already implied by matrix copositivity—which motivates identifying convex subclasses. For signomials, convexity arises in three distinct forms: ordinary convexity in the original variables $x \in \mathbb{R}_{++}^n$, log-coordinate convexity where $g(y)=f(e^y)$ is convex on $\mathbb{R}^n$, and log-log convexity where $f>0$ and $\log f(e^y)$ is convex, the structural foundation of disciplined geometric programming (DGP).

Existing frameworks such as DGP certify log-log convexity by construction through pre-classified atoms and curvature-preserving composition rules, whereas SAGE certificates and relative-entropy hierarchies target nonnegativity and global relaxations. When signomial coefficients and exponents are learned directly from data—as in sparse signomial regression or symbolic equation learning—the resulting models need not follow DGP syntax and carry no a priori curvature guarantee. Moreover, while prior work established strong NP-hardness for recognizing global convexity of quartic polynomials (Ahmadi et al., 2013) and box convexity of cubic polynomials (Ahmadi and Hall, 2020), those results do not directly settle transformed signomial convexity: exponential reparameterization distorts Hessian curvature, the outer logarithm in log-log convexity introduces a nonlinear gradient outer-product term alongside a positivity promise, and compact-domain hardness does not automatically imply global hardness because a function convex on a box can exhibit negative curvature outside it.

To resolve whether any of these three convexity notions can be efficiently tested for arbitrary signomials, the authors build a polynomial-to-signomial reduction framework starting from gap-promise polynomial convexity problems (CBGC and GQGC) with inverse-polynomial curvature margins. **Core idea: apply the canonical exponential deformation $\phi_h(t)=(e^{ht}-1)/h$ to transfer polynomial Hessian curvature gaps onto compact-box exponential signomials with $O(h)$ error, shift and scale the result to enforce strict positivity while suppressing the gradient outer-product term in the log-curvature matrix, and add a coupled double-exponential auxiliary function $\Psi_L(y)$ that dominates exterior curvature in all directions without destroying an interior negative-curvature witness.**

## Method

### Overall Architecture
The proof architecture is organized around gap-preserving reductions from strongly NP-hard polynomial gap-convexity instances $p$: cubic box gap convexity (CBGC) on $[-1,1]^n$ for constrained variants, and global quartic gap convexity (GQGC) on $\mathbb{R}^n$ for unconstrained variants. Each source instance promises either uniform strong convexity ($\kappa_\Omega(p) \ge \gamma_+$) or a strict negative-curvature witness ($\kappa_\Omega(p) \le -\gamma_-$) with inverse-polynomial margins and polynomially bounded rational coefficients. Original-variable convexity follows directly via affine or linear variable substitutions. For the two transformed notions, the reduction proceeds in stages: first approximating $p$ on the unit box by an exponential signomial $q_h = p \circ \Phi_h$, then applying a shift-and-scale transform $g_0 = 1 + \varepsilon q_h$ when targeting log-log convexity, and finally adding a coupled double-exponential globalizer $\delta_L \Psi_L(y)$ to extend the curvature separation from the unit box to all of $\mathbb{R}^n$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Polynomial Gap-Convexity Instance p<br/>(CBGC box / GQGC global)"] --> B["Two-Sided Gap Strengthening & Original-Variable Reduction<br/>Affine map or u-v linear map"]
    A --> C["Canonical Exponential Deformation<br/>phi_h(t) = (e^(ht)-1)/h yielding q_h"]
    C -->|Constrained log-coordinate| D["Theorem 3.1: Compact Strong NP-Hardness"]
    C --> E["Log-Curvature Shift-and-Scale<br/>g_0 = 1 + eps * q_h"]
    E -->|Constrained log-log| F["Theorem 3.2: Compact Strong NP-Hardness"]
    C --> G["Coupled Double-Exponential Globalizer<br/>Add delta_L * Psi_L(y)"]
    E --> G
    G --> H["Theorems 4.2 & 4.3: Global Strong NP-Hardness<br/>(Log-Coordinate & Log-Log)"]
```

### Key Designs

**1. Two-Sided Gap Strengthening & Original-Variable Reduction: Upgrading GQGC to symmetric margins and settling original-variable convexity**

Global gap-preserving reductions require both a positive strong-convexity margin $\gamma_+$ and an interior negative-curvature witness inside $[-1/2,1/2]^n$, whereas the classical quartic convexity hardness construction of Ahmadi et al. (2013) only yields a one-sided gap ($\gamma_+ = 0$). In Appendix A.1, the authors combine the biquadratic Independent Set reduction of Ling et al. (2010) and the Motzkin–Straus identity with the homogeneous quartic polynomial $P_b(w)$ of Ahmadi et al. (2013). By degree-four homogeneity, any unit-sphere negative-curvature witness scales down to $\widehat{w} \in [-1/2,1/2]^n$ with curvature at most $-1/(2K)$; adding the quadratic term $\frac{1}{8K}\|w\|_2^2$ then produces symmetric inverse-polynomial margins $\gamma_+ = \gamma_- = 1/(4K)$ while keeping rational numerators and denominators polynomially bounded.

With CBGC and two-sided GQGC in place, Theorem 2.1 proves strong NP-hardness of original-variable signomial convexity without approximation. For the constrained case on $X = [1,2]^n$, the affine bijection $T(x)=2x-3\mathbf{1}$ maps $X$ onto $[-1,1]^n$ with $\nabla^2 f(x) = 4\nabla^2 p(T(x))$. For the unconstrained case on $\mathbb{R}_{++}^{2n}$, setting $f(u,v) = p(u-v)$ exploits the surjectivity of $(u,v) \mapsto u-v$ so that $f$ is convex on the positive orthant if and only if $p$ is globally convex on $\mathbb{R}^n$. Because polynomials are valid signomials on $\mathbb{R}_{++}^n$ and fixed degree keeps encoding size polynomial, both original-variable variants are strongly NP-hard.

**2. Canonical Exponential Deformation: Approximating polynomial Hessians uniformly on the unit box to $O(h)$ accuracy**

To prove hardness for log-coordinate convexity, a low-degree polynomial $p(y)$ must be mapped to an exponential form $q_h(y) = f_h(e^y)$ without flipping the sign of its minimum Hessian eigenvalue. The paper defines a coordinatewise deformation $\Phi_h(y)=(\phi_h(y_1),\dots,\phi_h(y_n))^\top$ and sets $q_h(y)=p(\Phi_h(y))$, using the first-order exponential approximation to the identity:

$$\phi_h(t)=\frac{e^{ht}-1}{h}.$$

Applying the chain rule decomposes $\nabla^2 q_h(y) - \nabla^2 p(y)$ into three errors: a Jacobian error from $\phi_h'(t)=e^{ht}$ deviating from $1$, an argument error from $\Phi_h(y)$ deviating from $y$, and a diagonal second-derivative error proportional to $\phi_h''(t)=he^{ht}$ times first partials of $p$. For $|t|\le 1$ and $0 < h \le 1/2$, Taylor bounds show all three deviations are $O(h)$ (at most $2h$, $h$, and $2h$) and guarantee $\Phi_h([-1,1]^n) \subseteq [-2,2]^n$. Combining rational bounds $G_p, H_p, L_p$ on the gradient, Hessian, and Hessian Lipschitz constant of $p$ over $[-2,2]^n$, Lemma 2.2 establishes the uniform perturbation bound:

$$\sup_{y\in[-1,1]^n}\left\|\nabla^2 q_h(y)-\nabla^2 p(y)\right\|_2 \le (L_p+6H_p+2G_p)h.$$

By Weyl's inequality, selecting a rational step size $h = \min\{1/2, \gamma/\overline{C}_{\mathrm{err}}(p)\}$ of inverse-polynomial magnitude keeps the perturbation below $\frac{1}{2}\min\{\gamma_+,\gamma_-\}$, preserving both positive and negative curvature margins. Expanding each monomial of fixed degree $d \in \{3,4\}$ produces only $O(n^d)$ exponential terms with polynomially bounded rational coefficients and exponents, directly yielding strong NP-hardness for constrained log-coordinate convexity (Theorem 3.1).

**3. Log-Curvature Shift-and-Scale: Enforcing positivity and suppressing the gradient outer-product term**

Log-log convexity requires $g(y)=f(e^y) > 0$ and $\nabla^2 \log g(y) \succeq 0$, which is equivalent to positive semidefiniteness of the log-curvature matrix:

$$M_g(y)=g(y)\nabla^2 g(y)-\nabla g(y)\nabla g(y)^\top \succeq 0.$$

Unlike ordinary Hessian convexity, subtracting the rank-one gradient outer product $-\nabla g\nabla g^\top$ can destroy small positive curvature in Yes instances, while both Yes and No instances must satisfy strict positivity. Starting from the box approximation $q_h$, the reduction defines $g_h(y) = 1 + \varepsilon q_h(y)$ with rational $\varepsilon \le \min\{1/(2B_0), \gamma_+/(4B_1^2)\}$, where $B_0$ and $B_1$ bound $|q_h|$ and $\|\nabla q_h\|_2$ on $[-1,1]^n$. This guarantees $g_h \ge 1/2$ throughout the box and yields $M_{g_h} = \varepsilon g_h \nabla^2 q_h - \varepsilon^2 \nabla q_h \nabla q_h^\top$. Because the curvature term scales linearly in $\varepsilon$ whereas the adverse rank-one term scales quadratically as $\varepsilon^2$, Yes instances retain $\lambda_{\min}(M_{g_h}(y)) \ge \varepsilon\gamma_+/4 > 0$; in No instances, the negative semidefinite rank-one term only reinforces the negative eigenvalue at the witness point, establishing strong NP-hardness for constrained log-log convexity (Theorem 3.2).

**4. Coupled Double-Exponential Globalizer: Dominating exterior curvature in every direction while preserving the interior witness**

Extending box hardness to $\mathbb{R}^n$ is nontrivial because a Yes instance convex on $[-1,1]^n$ can become arbitrarily nonconvex when $R = \|y\|_\infty > 1$. A naive diagonal penalty $\sum_i(e^{Ly_i}+e^{-Ly_i})$ concentrates rapid growth along the single dominant coordinate $e_i$ and fails to counteract negative curvature in orthogonal directions. The authors resolve this by coupling fast growth along every coordinate $i$ with unit-rate exponentials along every coordinate $j$:

$$\Psi_L(y)=\sum_{i,j=1}^n (e^{Ly_i}+e^{-Ly_i})(e^{y_j}+e^{-y_j}) = \sum_{i,j=1}^n \sum_{s,t\in\{-1,1\}} e^{sLy_i+ty_j},\quad L>1.$$

Lemma 4.1 shows that $\Psi_L$ is positive, globally convex, and globally log-convex (as a sum of affine exponentials whose log is log-sum-exp). Pairing the $t=\pm 1$ terms for each $j$ transfers the dominant $e^{LR}$ growth into every coordinate direction, yielding uniform spectral lower bounds $\lambda_{\min}(\nabla^2 \Psi_L(y)) \ge 2e^{(L-1)R}$ and $\lambda_{\min}(M_{\Psi_L}(y)) \ge 4e^{2LR}$, alongside polynomial-times-exponential upper bounds on $\Psi_L$, its derivatives, and $M_{\Psi_L}$.

The global reductions form $Q_L = q + \delta_L \Psi_L$ (log-coordinate) and $G_L = g_0 + \delta_L \Psi_L$ (log-log). First, $\delta_L > 0$ is chosen inverse-polynomially small so that inside the inner witness box $[-1/2,1/2]^n$ the added perturbation—including the nonlinear cross-term $\delta_L\mathcal{C}(g_0,\Psi_L)$ and quadratic term $\delta_L^2 M_{\Psi_L}$ in $M_{G_L}$—offsets at most half of the negative-curvature margin, keeping No instances nonconvex. Outside the unit box ($R \ge 1$), since $q$ has exponent $\ell_1$-norm bound $D \le 2$, choosing $L > D+1$ makes the positive auxiliary term grow strictly faster in $R$ than all adverse terms (as well as guaranteeing global positivity $G_L(y) > 0$). Because the inner-box upper bound grows with base $e^{1/2} < 5/3$ while the exterior lower bound grows with base $e > 8/3$, enforcing domination at $R=1$ reduces to exponential inequalities in $(8/5)^L$ and $(64/25)^L$, which are satisfied by an integer $L = O(\log n)$. Consequently, $\delta_L$ and the $4n^2$ added terms maintain polynomial encoding length, completing the strong NP-hardness proofs for unconstrained log-coordinate convexity (Theorem 4.2) and unconstrained log-log convexity (Theorem 4.3).

## Key Experimental Results

### Main Results
As a purely theoretical complexity paper, there are no empirical benchmarks; the table below summarizes the six main strong NP-hardness theorems established by the paper.

| Target Recognition Problem | Domain Variant | Source Problem | Key Reduction Construction | Complexity & Encoding |
|---|---|---|---|---|
| `Signomial-Convexity` | Compact box $[1,2]^n \subset \mathbb{R}_{++}^n$ | CBGC (cubic) | Affine bijection $T(x)=2x-3\mathbf{1}$ | Strongly NP-hard (Thm 2.1), poly encoding |
| `Signomial-Convexity` | Global $\mathbb{R}_{++}^{2n}$ | GQGC (quartic) | Linear surjection $f(u,v)=p(u-v)$ | Strongly NP-hard (Thm 2.1), poly encoding |
| `Log-Coordinate-Convexity` | Compact box $[-1,1]^n$ | CBGC (cubic) | Exponential deformation $q_h=p\circ\Phi_h$ | Strongly NP-hard (Thm 3.1), $h=1/\mathrm{poly}(n)$ |
| `Log-Log-Convexity` | Compact box $[-1,1]^n$ ($f>0$) | CBGC (cubic) | Shift-and-scale $g_h=1+\varepsilon q_h$ | Strongly NP-hard (Thm 3.2), $\varepsilon=1/\mathrm{poly}(n)$ |
| `Log-Coordinate-Convexity` | Global $\mathbb{R}^n$ | Two-sided GQGC | Globalizer $Q_L=q+\delta_L\Psi_L$ | Strongly NP-hard (Thm 4.2), $L=O(\log n)$ |
| `Log-Log-Convexity` | Global $\mathbb{R}^n$ ($f>0$) | Two-sided GQGC | Globalizer $G_L=g_0+\delta_L\Psi_L$ | Strongly NP-hard (Thm 4.3), $L=O(\log n)$ |

### Ablation Study
The theoretical component analysis below summarizes the quantitative role of each proof ingredient and how the reduction fails without it.

| Proof Component | Quantitative Guarantee | Failure Mode if Omitted / Replaced |
|---|---|---|
| Two-sided GQGC (Appendix A.1) | $\gamma_+=\gamma_-=\frac{1}{4K}$, witness $\widehat{w}\in[-1/2,1/2]^n$ | Original one-sided $\gamma_+=0$ cannot absorb any $O(h)$ Hessian perturbation |
| Canonical deformation $\phi_h(t)=(e^{ht}-1)/h$ | $\|\nabla^2 q_h-\nabla^2 p\|_2 \le (L_p+6H_p+2G_p)h$ | Direct exponential substitution distorts Hessian eigenvalues |
| Shift-and-scale $g_0=1+\varepsilon q_h$ | $g_0\ge 1/2$, Yes margin $\lambda_{\min}(M_{g_0})\ge \varepsilon\gamma_+/4$ | Positivity can fail and $-\nabla g\nabla g^\top$ can destroy positive curvature |
| Coupled auxiliary $\Psi_L(y)$ ($4n^2$ terms) | $\lambda_{\min}(\nabla^2\Psi_L)\ge 2e^{(L-1)R}$, $\lambda_{\min}(M_{\Psi_L})\ge 4e^{2LR}$ | Diagonal $\sum_i(e^{Ly_i}+e^{-Ly_i})$ lacks curvature in non-dominant directions |
| Logarithmic exponent $L=O(\log n)$ | $(8/5)^L$ and $(64/25)^L$ dominate $\mathrm{poly}(n,L)$ factors | Polynomial $L$ causes exponential denominator blow-up in $\delta_L$, breaking strong NP-hardness |

### Key Findings
- All six recognition problems are **strongly NP-hard**: hardness persists even when all rational coefficients and exponents have polynomially bounded numerators and denominators and curvature gaps are inverse-polynomial in $n$.
- Compact-domain hardness and global hardness require distinct arguments: global reductions must simultaneously preserve an interior nonconvexity witness in $[-1/2,1/2]^n$ while forcing positive curvature across the entire exterior $\|y\|_\infty \ge 1$.
- Global log-log convexity is strictly more delicate than log-coordinate convexity because $M_g$ is nonlinear under addition (generating the cross-term $\delta_L \mathcal{C}(g_0,\Psi_L)$) and global positivity $G_L(y) > 0$ must hold in both Yes and No cases; remarkably, a single $L = O(\log n)$ satisfies all three domination inequalities simultaneously.

## Highlights & Insights
- **First-order Taylor bridge from polynomials to signomials**: Using $\phi_h(t)=(e^{ht}-1)/h$ drives all three derivative deviations ($E_0, E_1, E_2$) to $O(h)$ simultaneously while expanding directly into a polynomial-size rational-exponent signomial.
- **Directional curvature transfer via $\Psi_L$**: Multiplying $(e^{Ly_i}+e^{-Ly_i})$ by $(e^{y_j}+e^{-y_j})$ across all pairs $(i,j)$ converts single-coordinate growth into uniform isotropic lower bounds for both the Hessian and the log-curvature matrix with only $4n^2$ terms, a reusable trick for globalizing exponential-family reductions.
- **Spatial separation ($1/2$ vs. $1$) preserves strong NP-hardness**: Confining the negative witness to $[-1/2,1/2]^n$ while taking over outside $[-1,1]^n$ creates an exponential base gap ($e^{1/2}<5/3$ vs. $e>8/3$), allowing $L=O(\log n)$ to overwhelm polynomial factors without blowing up bit complexity.
- **Practical implication for learned signomial models**: Data-driven signomial regression and symbolic equation discovery cannot rely on black-box post-hoc convexity detection; tractable optimization requires either enforcing DGP-compliant structure during learning or developing sound sufficient certificates.

## Limitations & Future Work
- **Worst-case complexity only**: The paper settles hardness for general signomials but does not delineate tractable subclasses (e.g., bounded term count, restricted sign patterns, or sparse interaction graphs) where polynomial-time recognition may exist.
- **Structure of hard instances**: The global constructions use $O(n^4)$ expanded terms plus $4n^2$ auxiliary terms with $L=O(\log n)$; whether recognition remains hard for near-posynomials with only a constant number of negative terms remains open.
- **Future directions**: As noted in the conclusion, these negative results motivate designing sound, efficiently verifiable sufficient certificates and systematically improvable convex relaxation hierarchies (akin to SAGE / relative-entropy methods) specifically tailored to certifying signomial convexity.

## Related Work & Insights
- **vs Ahmadi et al. (2013) & Ahmadi and Hall (2020)**: Prior work established strong NP-hardness for global quartic and box cubic polynomial convexity; this paper strengthens GQGC to two-sided inverse-polynomial margins and overcomes the nonlinear curvature distortions of exponential and log-log transformations to cover all six signomial convexity recognition problems.
- **vs Disciplined Geometric Programming (Agrawal et al., 2019; Boyd et al., 2007)**: DGP guarantees log-log convexity syntactically via atomic rules, covering only compliant expressions; this paper proves the complementary negative result that recognizing log-log convexity for arbitrary (e.g., data-fitted) signomials outside such syntax is strongly NP-hard.
- **vs SAGE & Relative-Entropy Relaxations (Chandrasekaran & Shah, 2016; Murray et al., 2021)**: Existing algebraic methods focus on certifying signomial nonnegativity and building global optimization relaxations rather than testing convexity; this work closes the recognition complexity gap and motivates analogous certificate hierarchies for convexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First comprehensive proof that all three signomial convexity notions are strongly NP-hard both locally and globally, resolving a foundational complexity question.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Pure theory paper; all theorems, lemmas, and explicit quantitative constants (including full appendix proofs) are rigorously derived and self-consistent.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition that progresses smoothly from the gap-convexity framework to local exponential approximations and global auxiliary constructions.
- Value: ⭐⭐⭐⭐⭐ Establishes a sharp theoretical boundary for signomial optimization, DGP, and learned scientific models, pointing future research toward structured subclasses and sufficient certificates.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Bilevel Optimization with Lower-Level Uniform Convexity: Theory and Algorithm](../../ICLR2026/optimization/bilevel_optimization_with_lower-level_uniform_convexity_theory_and_algorithm.md)
- [\[ICLR 2026\] Πnet: Optimizing Hard-Constrained Neural Networks with Orthogonal Projection Layers](../../ICLR2026/optimization/pinet_optimizing_hard-constrained_neural_networks_with_orthogonal_projection_lay.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2027\] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences](from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence.md)

</div>

<!-- RELATED:END -->
