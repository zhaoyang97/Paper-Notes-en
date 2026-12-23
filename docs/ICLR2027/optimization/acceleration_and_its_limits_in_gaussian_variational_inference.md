---
title: >-
  [Paper Note] Acceleration and its Limits in Gaussian Variational Inference
description: >-
  [ICLR 2027][Optimization & Theory][Gaussian Variational Inference] Establishes a \kappa^{1-o(1)} query lower bound for pointwise-access GVI under curvature bounds alone and recovers \sqrt{\kappa} stochastic acceleration via variance-reduced estimators under small Hessian variation.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Gaussian Variational Inference
  - Accelerated Optimization
  - Query Complexity
  - Variance Reduction
date: 2026-12-19
content_hash: 98607cab73fcd801
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/) for clean math rendering, diagrams, and cross-venue search.

# Acceleration and its Limits in Gaussian Variational Inference

**Conference**: ICLR 2027  
**arXiv**: [2610.21020](https://arxiv.org/abs/2610.21020)  
**OpenReview**: [https://openreview.net/forum?id=mKsRKa8Rbj](https://openreview.net/forum?id=mKsRKa8Rbj)  
**Area**: Optimization & Theory  
**Keywords**: Gaussian Variational Inference, Accelerated Optimization, Query Complexity, Variance Reduction, Strongly Log-Concave Distributions  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/](https://en.papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/)  

## TL;DR
This paper delineates the theoretical limits and possibilities of momentum-based acceleration in full-covariance Gaussian variational inference (GVI): while exact Gaussian expectations yield the classical $O(\sqrt{\kappa}\log(1/\varepsilon))$ rate, pointwise derivative access faces a $\kappa^{1-o(1)}$ query lower bound under curvature bounds alone, which can be overcome by variance-reduced stochastic accelerated methods when Hessian variation is sufficiently small.

## Background & Motivation
Variational inference (VI) recasts Bayesian posterior approximation as optimization over a tractable family of distributions. Full-covariance Gaussian variational inference (GVI) is a canonical testbed for VI optimization theory because, when parameterized by the mean and a covariance square-root factor (Cholesky or symmetric positive definite), the expected-potential term inherits strong convexity and smoothness directly from a strongly log-concave, log-smooth target potential $V$. In deterministic convex optimization, Nesterov momentum improves the condition-number dependence from $O(\kappa \log(1/\varepsilon))$ to $O(\sqrt{\kappa} \log(1/\varepsilon))$, and parallel advances in Langevin-based MCMC have recently begun achieving sublinear condition-number complexity for strongly log-concave sampling.

Extending this $\sqrt{\kappa}$ speedup to practical GVI runs into a fundamental bottleneck. Exact Gaussian expectations are rarely available; instead, algorithms only query $V$ and its derivatives pointwise and must estimate expectations via Monte Carlo. In accelerated stochastic optimization, total complexity adds a variance term $\sigma^2/(\alpha\varepsilon)$ to the accelerated iteration count. For standard reparameterization estimators, gradient variance scales as $\beta^2 \operatorname{tr}(\Sigma)$, inflating the query complexity to $\kappa^2$ and completely erasing the gains from momentum.

This raises a deeper question beyond any single estimator: under standard curvature assumptions ($\alpha I \preceq \nabla^2 V \preceq \beta I$) and pointwise derivative access, can any randomized algorithm achieve uniform $\sqrt{\kappa}$ query complexity for GVI, and if not, what additional structure restores acceleration? **Core idea: construct a family of strongly log-concave targets with a hidden high-dimensional cap to prove an information-theoretic $\kappa^{1-o(1)}$ query lower bound under curvature bounds alone, then introduce a Hessian-Lipschitz assumption and design finite-difference and score-corrected variance-reduced accelerated methods that recover $O(\sqrt{\kappa}\log(2\Delta_0/\varepsilon))$ iteration and query complexity when Hessian variation is small.**

## Method

### Overall Architecture
The paper studies minimizing the GVI objective $F(m, A) = \mathbb{E}_{\xi \sim \mathcal{N}(0, I_d)}[V(m + A\xi)] - \log\det A$, where $\Sigma = AA^\top$ and $A$ is either a lower-triangular Cholesky factor $L \in \mathbb{T}_{++}^d$ or a symmetric positive definite square root $C \in \mathbb{S}_{++}^d$. The analysis proceeds in three stages: establishing an idealized $\sqrt{\kappa}$ benchmark via deterministic accelerated proximal gradient (APG) with exact Gaussian expectations; proving a nearly linear $\kappa^{1-o(1)}$ query lower bound under pointwise access to finite-order derivatives; and recovering stochastic $\sqrt{\kappa}$ acceleration under a Hessian-Lipschitz condition via four variance-reduced accelerated algorithms (first- and second-order pairs in Cholesky and symmetric-root coordinates).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Strongly Log-Concave Target V<br/>αI ⪯ ∇²V ⪯ βI"] --> B["Exact-Expectation Benchmark<br/>Composite APG attains √κ"]
    A -->|Pointwise derivative access| C["Hidden-Cap Query Lower Bound<br/>Any algorithm needs κ^(1-o(1))"]
    C -->|Add Hessian-Lipschitz| D["Cholesky FD & Paired Proximal Acceleration<br/>1st-order FD / 2nd-order Paired"]
    C -->|Add Hessian-Lipschitz| E["Symmetric-Root Score-Corrected Acceleration<br/>1st-order STL / 2nd-order Price-STL"]
    D --> F["Recover √κ Total Query Complexity<br/>under Small Hessian Variation"]
    E --> F
```

### Key Designs

**1. Exact-Expectation Benchmark: Composite APG in Covariance-Factor Coordinates**

When $\alpha I \preceq \nabla^2 V(x) \preceq \beta I$, the Gaussian isotropy identity $\mathbb{E}\|u + U\xi\|^2 = \|u\|^2 + \|U\|_F^2$ ensures that the expected potential $E(m, A) = \mathbb{E}_\xi[V(m + A\xi)]$ is globally $\alpha$-strongly convex and $\beta$-smooth on the entire Euclidean ambient space $\mathbb{R}^d \times \mathcal{A}$ for both Cholesky ($L$) and symmetric square-root ($C$) parameterizations. Meanwhile, the negative entropy $h(A) = -\log\det A$ is closed and convex with a closed-form proximal map: it applies $\phi_\eta(y) = (y + \sqrt{y^2 + 4\eta})/2$ to the diagonal entries of $L$ (leaving strictly lower-triangular entries untouched) or to the eigenvalues of $C$.

Because $\nabla E(y_k)$ remains well defined even if a momentum-extrapolated iterate $y_k$ steps outside the positive-definite cone, and the proximal map projects the next iterate back into $\mathcal{A}_{++}$, standard Euclidean APG (Algorithm 1) applies without manifold distortion. It achieves $F(q_k) - F^\star \le (1 - \kappa^{-1/2})^k \Delta_0$ and reaches excess reverse KL at most $\varepsilon$ in $T_\varepsilon = \lceil \sqrt{\kappa}\log(\Delta_0/\varepsilon) \rceil$ exact-expectation calls, confirming that the barrier to stochastic acceleration is purely estimation variance rather than geometry.

**2. Hidden-Cap Query Lower Bound: Curvature Bounds Alone Preclude Uniform Acceleration**

To prove that no pointwise-derivative algorithm can bypass the condition-number barrier under $\alpha I \preceq \nabla^2 V \preceq \beta I$ alone, the authors construct a family of smooth potentials $\{V_v : v \in \mathbb{S}^{d-1}\}$ in dimension $d = \Theta((\log\kappa)^2)$ (normalized to $\alpha=1, \beta=\kappa$). Starting from a Euclidean ball $B$ of radius $a = (1 + R^{-1/2})\sqrt{d}$, each target slices off a small cap along a hidden unit direction $v$ via the half-space $H_v = \{x : v^\top x \le R\}$, forming $K_v = B \cap H_v$, and adds a mollified squared-distance penalty:

$$V_v(x) = \frac{1}{2}\|x\|^2 + (\kappa - 1)\, e_{K_v}^{\tau}(x), \qquad V_B(x) = \frac{1}{2}\|x\|^2 + (\kappa - 1)\, e_B^{\tau}(x)$$

The threshold $R$ is calibrated by $\frac{\kappa-1}{2}\mathbb{E}[(G - R)_+^2] = 1$ for $G \sim \mathcal{N}(0,1)$, guaranteeing that the standard normal initialization $\gamma = \mathcal{N}(0, I_d)$ has a uniformly bounded initial gap $F_{V_v}(\gamma) - F_{V_v}^\star = 1 + o(1)$ across the entire family. Outside the hidden cap ($v^\top \Pi_B x \le R - \tau$), $V_v$ and the isotropic reference $V_B$ share identical values and derivatives of all finite orders, so any fixed query distinguishes them with probability at most $O(\kappa^{-1}\exp(C(\log\kappa)^{3/4}))$. Conversely, any fixed Gaussian $q$ independent of $v$ can simultaneously stay close to $\gamma$ in KL divergence and suppress the tail penalty along $v$ for at most an exponentially small fraction $e^{-cR^2}$ of directions. A transcript coupling and union bound over $N$ queries show that any randomized algorithm using derivatives of fixed finite order must make $N \ge \kappa\exp(-C(\log\kappa)^{3/4}) = \kappa^{1-o(1)}$ queries to attain a fixed expected accuracy $\varepsilon_0$, ruling out any uniform $\widetilde{O}(\operatorname{poly}(d)\kappa^p)$ rate with $p < 1$.

**3. Cholesky FD & Paired Proximal Acceleration: Canceling Quadratic Variance via Local Curvature**

The lower-bound construction relies on an abrupt Hessian jump along the hidden cap boundary. Introducing a Hessian-Lipschitz bound $\|\nabla^2 V(x) - \nabla^2 V(y)\|_{\mathrm{op}} \le L_H \|x - y\|_2$ (with dimensionless $\lambda_H = L_H / \alpha^{3/2}$), the authors build control-variate estimators in Cholesky coordinates that become exact whenever $V$ is quadratic ($L_H = 0$). The first-order finite-difference estimator $G^{\mathrm{FD}}$ approximates $\nabla^2 V(m)$ via $d$ coordinate differences $D_\nu(m; e_j) = (\nabla V(m + \nu e_j) - \nabla V(m))/\nu$, forms the residual $r_\nu(m, L; \xi) = \nabla V(m + L\xi) - \nabla V(m) - D_\nu(m)L\xi$, and returns:

$$G^{\mathrm{FD}}(m, L; \xi) = \bigl(\nabla V(m) + r_\nu(m, L; \xi),\ \operatorname{low}(D_\nu(m)L + r_\nu(m, L; \xi)\xi^\top)\bigr)$$

Sharing the $d+1$ calibration gradients across a batch of $b$ samples costs $d + 1 + b$ first-order calls per step while bounding estimator variance by $O(L_H^2 d \|L\|_F^4)$. To prevent $\|L\|_F$ from growing and inflating variance during momentum updates, the entropy regularizer $\bar{h}$ restricts $L$ to the Frobenius ball $\|L\|_F \le \sqrt{d/\alpha}$ containing $L_\star$; its constrained proximal step reduces to solving a univariate monotone KKT equation (Algorithm 2). Plugging in the second-order paired estimator $G^{\mathrm{paired}}$ (independent gradient and HVP samples) into the same update tightens the variance dimension factor from $d^3$ to $d^2$.

**4. Symmetric-Root Score-Corrected Acceleration: Calibration-Free Variance Reduction with Relative Noise**

To eliminate the $d+1$ per-step calibration overhead of finite differences, the authors switch to symmetric square-root coordinates $C \in \mathbb{S}_{++}^d$ and exploit the Gaussian score $\nabla_x \log q(X) = -C^{-1}\xi$ via sticking-the-landing (STL) and its Stein/Price second-order counterpart (Price-STL):

$$G^{\mathrm{STL}}(m, C; \xi) = \bigl(\nabla V(X) - C^{-1}\xi,\ \operatorname{sym}((\nabla V(X) - C^{-1}\xi)\xi^\top)\bigr)$$

$$G^{\mathrm{Price\text{-}STL}}(m, C; \xi) = \bigl(\nabla V(X) - C^{-1}\xi,\ \operatorname{sym}(\nabla^2 V(X)C) - C^{-1}\bigr)$$

Both are unbiased for the full objective gradient $\nabla F(m, C)$. Restricting iterates to the spectral box $K_C = \{(m, C) : \frac{1}{2\sqrt{\beta}} I \preceq C \preceq \frac{2}{\sqrt{\alpha}} I\}$ keeps $C^{-1}$ well conditioned and admits a globally $5\beta$-smooth extension of $F$ agreeing on $K_C$. On $K_C$, both estimators satisfy a relative-plus-additive second-moment bound $\mathbb{E}\|g_k - \nabla F\|^2 \le \frac{c_1}{b}\|\nabla F\|^2 + \frac{c_2 L_H^2}{b}$, where $c_1 = O(d)$ for STL and $c_1 = O(1)$ for Price-STL. Running a two-sequence projected acceleration scheme (Algorithm 3, $\eta = 1/(15\beta)$, $s = \sqrt{15\kappa}$) with $b$ chosen so that $c_1/b \le 1/2$ preserves $T_\varepsilon = O(\sqrt{\kappa}\log(2\Delta_0/\varepsilon))$ iterations for all four methods, yielding total accelerated query complexity whenever $\lambda_H^2 d^2 \lesssim \varepsilon \sqrt{\kappa}$. Appendix C.4 further refines Price-STL using global curvature oscillation $\omega_H$ and Frobenius Hessian Lipschitzness $L_{H,F}$, reducing the gradient-query sampling term to linear in $d$.

## Key Experimental Results

### Main Results
On $d=8$ Gaussian targets with $\kappa \in [10, 3000]$, Algorithm 3 with STL-proj ($b=64$) matches the theory: updates required to reach mean KL gap $\le 10^{-6}$ scale as $\sqrt{\kappa}$ with momentum versus $\kappa$ without. On non-Gaussian targets, the authors evaluate 17 algorithms—six accelerated/nonaccelerated matched pairs plus five baselines (DGG-Prox, DGG-STL, Price-SPGD, SVRGVI, FB-GVI)—on graph-probit posteriors constructed from five OpenML binary-classification datasets (Sonar $d=208$, Ionosphere $d=351$, WDBC $d=569$, Diabetes $d=768$, Banknote $d=1372$; $\tau=49$, $\kappa \in [69.4, 75.6]$) over 600 updates and five seeds. The table below summarizes hitting-time comparisons at $b=64$ across four relative gap thresholds (counts over 5 datasets: acc. earlier / nonacc. earlier / tied / neither reached):

| Matched Pair | Order & Coord. | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ |
|---|---|---|---|---|---|
| FD-prox (Alg. 2) | 1st, $L$ | 0 / 0 / 5 / 0 | 3 / 0 / 2 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 |
| FD-proj (Alg. 4) | 1st, $L$ | 5 / 0 / 0 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |
| STL-proj (Alg. 3) | 1st, $C$ | 2 / 3 / 0 / 0 | 2 / 2 / 0 / 1 | 2 / 0 / 0 / 3 | 1 / 0 / 0 / 4 |
| Paired-prox (Alg. 2) | 2nd, $L$ | 0 / 0 / 5 / 0 | 3 / 0 / 2 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 |
| Paired-proj (Alg. 4) | 2nd, $L$ | 5 / 0 / 0 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |
| Price-STL-proj (Alg. 3) | 2nd, $C$ | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |

In supplementary Bayesian logistic-regression experiments across the same five datasets and $b \in \{1, 8, 64\}$ ($\kappa \in [403, 1890]$, 90 matched comparisons), accelerated variants hit the $1\%$ threshold earlier in 65/90 cases, with Price-STL-proj winning 15/15.

### Ablation Study
To test the theoretical $b_{\mathrm{STL}} = \Omega(d)$ batch requirement of STL-proj, the authors vary $b \in \{8, 64, 256\}$ on all five graph-probit posteriors and report five-seed mean objective gaps $F(q_{600}) - F_{\mathrm{ref}}$:

| Dataset ($d$) | $b=8$ Acc. | $b=8$ Nonacc. | $b=64$ Acc. | $b=64$ Nonacc. | $b=256$ Acc. | $b=256$ Nonacc. |
|---|---|---|---|---|---|---|
| Sonar ($208$) | $1.01\times 10^{3}$ | $5.66\times 10^{-2}$ | $2.70\times 10^{-5}$ | $5.24\times 10^{-2}$ | $2.84\times 10^{-6}$ | $5.24\times 10^{-2}$ |
| Ionosphere ($351$) | $3.00\times 10^{3}$ | $9.27\times 10^{1}$ | $2.84\times 10^{-1}$ | $1.46\times 10^{0}$ | $1.09\times 10^{-5}$ | $1.46\times 10^{0}$ |
| WDBC ($569$) | $9.61\times 10^{3}$ | $1.28\times 10^{3}$ | $1.09\times 10^{1}$ | $2.56\times 10^{0}$ | $3.34\times 10^{-5}$ | $2.55\times 10^{0}$ |
| Diabetes ($768$) | $1.90\times 10^{4}$ | $9.95\times 10^{3}$ | $7.03\times 10^{2}$ | $2.33\times 10^{0}$ | $7.35\times 10^{-5}$ | $2.32\times 10^{0}$ |
| Banknote ($1372$) | $4.93\times 10^{4}$ | $3.71\times 10^{4}$ | $4.78\times 10^{3}$ | $3.61\times 10^{1}$ | $1.09\times 10^{0}$ | $3.57\times 10^{1}$ |

### Key Findings
- **Batch-size threshold mirrors theory**: Momentum severely degrades STL-proj at small batches ($b=8$ everywhere and $b=64$ on higher-dimensional WDBC, Diabetes, and Banknote), but at $b=256$ accelerated STL-proj beats its nonaccelerated counterpart on every dataset (reaching $1\%$ in 30–40 vs. 50–60 updates, with 1–5 orders of magnitude smaller final gaps), directly corroborating the $O(d)$ relative-noise coefficient in Theorem 4.2.
- **First-order vs. second-order query trade-offs**: Price-STL-proj achieves a 5/5 sweep across all thresholds at $b=64$ with final mean gaps below $6\times 10^{-6}$, while FD-prox and FD-proj incur an extra $d+1$ calibration gradients per step that shifts their cumulative gradient-query curves in high dimensions.
- **Structural conditioning in graph-probit models**: Increasing the Laplacian weight $\tau$ raises $\kappa$ linearly while keeping $L_H$ and the global curvature oscillation $\omega_H \le 1/2$ independent of $\tau$ and $d$, illustrating an exact regime where variance-reduced acceleration thrives.

## Highlights & Insights
- **Sharp separation between sampling and VI acceleration**: While recent Langevin and piecewise-deterministic MCMC algorithms approach sublinear $\kappa$ complexity under strong log-concavity alone, this paper's hidden-cap lower bound proves that full-covariance GVI measured in excess reverse KL cannot uniformly accelerate without stronger regularity. This overturns the intuition that optimization-based VI should be strictly easier to accelerate than sampling.
- **Clean constant-gap, zero-leakage lower-bound geometry**: By tuning the cap threshold $R$ in $d = \Theta((\log\kappa)^2)$, the authors simultaneously enforce $I_d \preceq \nabla^2 V_v \preceq \kappa I_d$, an $O(1)$ initial gap from $\mathcal{N}(0, I_d)$, and complete indistinguishability of all finite-order derivatives outside the cap. The technique is broadly transferable to query-complexity lower bounds for expectation-based stochastic optimization.
- **Complementary variance-reduction principles and tighter structural bounds**: FD/Paired eliminate quadratic variance via explicit local curvature, whereas STL/Price-STL convert variance into a relative-noise term plus $L_H^2$; Appendix C.4 further shows that replacing $L_H$ with global curvature oscillation $\omega_H$ drops the gradient-query dimension dependence to linear without even requiring third-order smoothness.

## Limitations & Future Work
- **Dependence on known problem constants**: All proposed accelerated algorithms require prior knowledge of $\alpha$, $\beta$ (and $L_H$ for theoretical batch sizing) to set fixed step sizes, momentum schedules, and feasible sets, without adaptive restarts or extensions to non-log-concave multimodal targets.
- **Logarithmic overhead and dimension looseness**: Fixed batch sizes introduce an extra $\log(2\Delta_0/\varepsilon)$ factor in the variance terms (removable via multistage increasing batches, as noted in Remark C.16), and the general upper bounds scale as $d^3$ (first-order) and $d^2$ (second-order), leaving a gap in optimal dimension dependence.
- **Uncharacterized geometry-aware acceleration**: Natural gradient and Bures–Wasserstein methods are subject to the same worst-case lower bound in Theorem 3.1 yet often excel empirically; identifying what additional target structure they exploit—and combining manifold geometry with variance-reduced momentum—remains open.

## Related Work & Insights
- **vs Domke et al. (2023) & Kim et al. (2024, 2026) (Stochastic GVI with Proximal / STL / Price Estimators)**: Prior analyses established convergence rates with linear or quadratic dependence on $\kappa$. This paper couples those variance-reduced estimators with Nesterov acceleration to achieve $\sqrt{\kappa}$ scaling under small Hessian variation, while proving why curvature bounds alone cannot suffice.
- **vs Lambert et al. (2022), Diao et al. (2023), & Luu et al. (2025) (Bures–Wasserstein Geometric GVI)**: Geometric forward-backward and SVRGVI methods operate on the Wasserstein manifold with $O(\kappa)$ or $O(\kappa^2)$ rates. Working in Euclidean covariance-factor coordinates avoids parallel-transport distortion and enables explicit proximal/projected momentum updates that outperform nonaccelerated geometric baselines empirically.
- **vs Chewi et al. (2022, 2024) & Altschuler et al. (2026) (Log-Concave Sampling Lower Bounds & Acceleration)**: Sampling lower bounds typically target total variation distance, and recent samplers achieve sublinear $\kappa$ scaling under strong log-concavity. This paper provides the first pointwise-derivative lower bound for GVI in excess reverse KL, pinpointing small Hessian variation as a key structural enabler for accelerated VI.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First information-theoretic $\kappa^{1-o(1)}$ query lower bound for pointwise-access full-covariance GVI, tightly paired with variance-reduced $\sqrt{\kappa}$ accelerated upper bounds under Hessian Lipschitzness.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Solid verification of $\sqrt{\kappa}$ scaling on Gaussians, 17-method comparisons across five graph-probit and five logistic-regression posteriors, and targeted batch ablations; adding higher-dimensional nonlinear posteriors would further broaden empirical scope.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear organization that keeps core theorems and intuition crisp in the main text while presenting complete, rigorous proofs and evaluation details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes foundational complexity boundaries for accelerated VI and gives concrete guidance on batch sizing, momentum stability, and first- vs. second-order estimator trade-offs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Adaptive gradient descent on Riemannian manifolds and its applications to Gaussian variational inference](../../ICLR2026/optimization/adaptive_gradient_descent_on_riemannian_manifolds_and_its_applications_to_gaussi.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICLR 2027\] Riemannian Newton Methods with Statistical Inference](riemannian_newton_methods_with_statistical_inference.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
