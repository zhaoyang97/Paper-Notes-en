---
title: >-
  [Paper Note] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation
description: >-
  [ICLR 2027][Optimization & Theory][Stochastic Approximation] Matches discrete stationary energy with local Ornstein-Uhlenbeck limits to prove law-uniform o(sqrt(a)) W2 Gaussian-mixture moment accuracy across multiple hyperbolic roots under finite-variance noise.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Stochastic Approximation
  - Constant-Step SGD
  - Wasserstein Distance
date: 2026-12-19
content_hash: 9f3a2d4ebfa13c12
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation/) for clean math rendering, diagrams, and cross-venue search.

# Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation

**Conference**: ICLR 2027  
**arXiv**: [2610.05595](https://arxiv.org/abs/2610.05595)  
**OpenReview**: [https://openreview.net/forum?id=FYYlblOF3l](https://openreview.net/forum?id=FYYlblOF3l)  
**Area**: Optimization & Theory  
**Keywords**: stochastic approximation, constant-step SGD, Gaussian mixture approximation, moment accuracy, Wasserstein distance  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation/](https://en.papernotes.org/ICLR2027/optimization/moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation/)  

## TL;DR
By matching discrete stationary descent dissipation with local Ornstein–Uhlenbeck (OU) limits, this paper proves law-uniform $o(\sqrt{a})$ $W_2$ Gaussian-mixture moment accuracy across multiple hyperbolic equilibria under finite-variance noise, justifying rootwise output covariances, expected loss gaps, and first-order mean shifts.

## Background & Motivation
With a constant learning rate $a$, stochastic gradient descent (SGD) and general stochastic approximation (SA) recursions never settle at a single point; instead, iterates keep fluctuating around equilibria. Local Gaussian models translate local curvature and gradient-noise covariance into quantitative predictions of output variance and expected objective gaps (Mandt et al., 2017; Yaida, 2019; Liu et al., 2021). Because these observables are second moments rather than mere distributional quantiles, weak convergence alone does not validate them.

Two coupled obstacles stand in the way of a rigorous justification. First, weak convergence is blind to quadratic tail mass: the sequence $(1-R^{-2})\mathsf{N}(0,1)+R^{-2}\delta_R$ converges weakly to $\mathsf{N}(0,1)$ as $R\to\infty$, yet its second moment approaches $2$, showing that vanishingly rare excursions can carry a nonvanishing share of variance. Existing single-center moment expansions and Gaussian approximations (Dieuleveut et al., 2020; Wei et al., 2025; Wang et al., 2026) bypass this via strong convexity, contractivity, or higher-order noise moments (third or fourth moments). Second, nonconvex landscapes feature multiple hyperbolic equilibria—both stable minima and saddles—whose local covariances differ, while their occupation weights depend on global communication and the chosen invariant law and need not even converge as $a\downarrow 0$.

Rather than passing through continuous-time SDE proxies or imposing strong convexity and higher moments, this paper works directly with the exact energy balance of discrete invariant laws. **Core idea: match the stationary descent dissipation of the discrete invariant law against the local OU Lyapunov energy identity to rule out hidden quadratic tail mass, upgrading weak multi-root Gaussian limits to law-uniform $W_2$ moment-accurate Gaussian mixtures weighted by each law's actual root occupations.**

## Method

### Overall Architecture
The paper analyzes constant-step SA iterates $X_{n+1}^{(a)} = X_n^{(a)} - a g(X_n^{(a)}) + a \xi(X_n^{(a)}, \zeta_{n+1})$ with i.i.d. observations $\zeta_n$ and conditionally centered innovations $\xi$ having finite second moments and root-continuous covariance $C(x)\to C_j$ at each root $m_j$. Under global confinement, a $C^2$ descent energy $U$, and finitely many hyperbolic roots $\mathcal{M}=\{m_1,\dots,m_\ell\}$, each invariant draw $X\sim\pi_a$ is assigned its nearest-root Voronoi label $J_a$ and rescaled displacement $Z_a=(X-m_{J_a})/\sqrt{a}$. The theory then progresses through four tightly linked components—from energy matching and tail control to all-root $W_2$ transport, observable moment formulas, and smooth-test convergence rates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Constant-step SA invariant law π_a<br/>(confinement + descent U + hyperbolic roots)"] --> B["Stationary Energy Matching<br/>concentration + energy match → ||Z_a||² UI"]
    B --> C["All-Root Mixture & Saddle Classification<br/>stable-subspace Lyapunov + actual-weight W_2"]
    C --> D["Observable Moments & Mean Shifts<br/>output covariance + 1/4-trace loss + O(a) bias"]
    C --> E["Noise Tails & Smooth-Test Rates<br/>(2+δ)-moment rates + sharp √a for t_3"]
```

### Key Designs

**1. Stationary Energy Matching: ruling out hidden quadratic tail mass under finite-variance noise**

Upgrading weak convergence to moment convergence requires proving uniform integrability of $\|Z_a\|^2$ uniformly across all invariant laws, so that rare excursions cannot smuggle $O(1)$ quadratic energy. Standard Foster–Lyapunov drift bounds (applied via a truncated Foster lemma that avoids assuming integrability a priori) establish invariant existence and scale concentration $\mathbb{E}\,\mathrm{dist}(X,\mathcal{M})^2 \le Ka$, but concentration alone cannot rule out events of probability $O(a)$ at distance $O(1)$.

The paper closes this gap by evaluating the descent dissipation $D(x)=\langle\nabla U(x), g(x)\rangle$ in two ways. First, combining root-set concentration with root continuity of $C(x)$ controls stationary innovation tails (Lemma A.3) without assuming uniform integrability on fixed root neighborhoods, yielding the discrete stationary energy balance:

$$\frac{\mathbb{E}D(X)}{a} = \frac{1}{2}\sum_{j=1}^{\ell} w_{a,j}\operatorname{tr}(E_j C_j) + o(1), \qquad E_j = D^2U(m_j).$$

Second, smooth cutoffs localize the discrete generator around each root, showing that every subsequential localized limit solves the stationary OU equation and therefore satisfies the exact same limiting energy identity. Because the global error bound gives $D(X)/a \ge c_U c_g^2 \|Z_a\|^2$, agreement between the limit of expectations and the expectation of the limit forces the quadratic tail $\mathbb{E}[\|Z_a\|^2\mathbf{1}\{\|Z_a\|>R\}]$ to vanish uniformly over $\pi\in\mathcal{I}_a$ (Theorem 3.2).

**2. All-Root Mixture & Saddle Classification: actual-weight $W_2$ transport and spectral excitation**

In landscapes with multiple equilibria, local covariances vary from root to root, noise covariances $C_j$ may be singular, and root occupation weights $w_{a,j}=\pi_a(\mathcal{C}_j)$ may oscillate without converging as $a\downarrow 0$. Moreover, a saddle point can retain asymptotic mass if the local noise happens to lie entirely inside its stable subspace.

To treat all hyperbolic roots uniformly, the paper uses the real spectral projectors $P_j^s$ and $P_j^u = I - P_j^s$ onto the positive- and negative-real-part generalized eigenspaces of $A_j=Dg(m_j)$, defining the local covariance on the stable subspace as $\bar{S}_j = \int_0^\infty e^{-A_j t}P_j^s C_j (P_j^s)^T e^{-A_j^T t}\,\mathrm{d}t$ (reducing to the Lyapunov equation $A_j S_j + S_j A_j^T = C_j$ at stable roots, with singular $C_j$ permitted). A hyperbolic OU classification lemma proves that a saddle retains positive limit mass only if $P_j^u C_j (P_j^u)^T = 0$; whenever this projection is nonzero—covering defective Jordan blocks missed by standard left-eigenvector criteria—its weight $w_{a,j}$ vanishes uniformly. Assembling the mixture with each invariant law's actual finite-$a$ weights, $\bar{G}_{a,\pi}=\sum_j w_{a,j}\mathsf{N}(m_j, a\bar{S}_j)$, the same-label scaled transport cost $D_a(\pi)^2 = \sum_{j:w_{a,j}>0} w_{a,j} W_2^2(\mathcal{L}(Z_a\mid J_a=j), \bar{\Gamma}_j)$ satisfies $\sup_{\pi\in\mathcal{I}_a} D_a(\pi)\to 0$ and $W_2(\pi, \bar{G}_{a,\pi}) \le \sqrt{a}\,D_a(\pi) = o(\sqrt{a})$ (Theorem 3.3), cleanly separating local fluctuation geometry from global occupation weights.

**3. Observable Moments & Mean Shifts: propagating covariances, quarter-trace losses, and $O(a)$ biases**

Moment accuracy immediately justifies downstream observable predictions within each nonvanishing component ($\liminf_a w_{a,j}>0$). For any globally Lipschitz map $f$ differentiable at $m_j$, output covariance converges as $a^{-1}\operatorname{Cov}(f(X)\mid \mathcal{C}_j)\to Df(m_j)\bar{S}_j Df(m_j)^T$. For gradient drift $g=\nabla F$ at a stable minimum $m_j$, the linear term vanishes and the scaled objective gap converges weakly to the generalized chi-square law $\frac{1}{2}G_j^T H_j G_j$ while its expectation converges to the quarter-trace formula:

$$\frac{\mathbb{E}[F(X)-F(m_j)\mid \mathcal{C}_j]}{a} \to \frac{1}{2}\operatorname{tr}(H_j S_j) = \frac{1}{4}\operatorname{tr} C_j.$$

While a centered Gaussian captures $O(\sqrt{a})$ fluctuations, drift curvature induces a systematic $O(a)$ mean shift. By tightening the cutoff flux error to $o(a^2)$ and expanding the rootwise drift balance without requiring third innovation moments, Theorem 4.3 derives $\mathbb{E}[\mathbf{1}_{\mathcal{C}_j}(X-m_j)] = a w_{a,j} b_j + o(a)$, where $(t_j)_r = \operatorname{tr}[D^2 g_r(m_j)\bar{S}_j]$ and $b_j = -\frac{1}{2}A_j^{-1}t_j$. For any $C^2$ observable $f$ with bounded Hessians (including a fixed test loss), the leading mean-shift coefficient splits into parameter bias plus curvature-covariance coupling, $k_{f,j} = Df(m_j)b_j + \frac{1}{2}(D^2 f(m_j):\bar{S}_j)$. Under independent with-replacement mini-batches of size $B$, fluctuations scale as $\sqrt{a/B}$ and mean shifts as $a/B$.

**4. Noise Tails & Smooth-Test Rates: quantitative bounds and a sharp $\sqrt{a}$ endpoint for $t_3$ noise**

When stronger noise regularity is available, the paper quantifies local accuracy over bounded smooth tests $\mathcal{H}_{2,\delta}$ with $\delta$-Hölder second derivatives (Corollary 5.1 and Theorem F.1). Centered additive noise with a finite $(2+\delta)$ moment ($0<\delta\le 1$) gives an $O(a^{\delta/2})$ error at every stable root, while state-dependent noise with locally bounded $(2+\delta)$ moments and $\beta$-Hölder covariance yields $O(a^{\delta/2}+a^{\beta/2}+\sqrt{a})$.

A striking boundary case is additive noise formed by an invertible linear transform of independent standardized Student $t_3$ coordinates, whose third absolute moment is infinite. Exploiting symmetry together with OU smoothing, the paper still proves an $O(\sqrt{a})$ bound on $\mathcal{H}_{2,1}$, and demonstrates on a scalar linear model with a cosine test that $\sqrt{a}$ is order-sharp (whereas Gaussian or Rademacher innovations achieve $O(a)$ on the same test).

## Key Experimental Results

### Main Results
First, a two-dimensional invariant-rectangle model with distinct root covariances $S_-=\operatorname{diag}(1/75,1/50)$ and $S_+=\operatorname{diag}(1/60,1/50)$ tests root-specific transport. At $a=0.0025$, measured scaled first-coordinate variances are $0.013363\pm 0.000054$ and $0.016691\pm 0.000104$ (matching $1/75\approx 0.013333$ and $1/60\approx 0.016667$). Along invariant mixtures whose weights alternate between $1/4$ and $3/4$, as $a$ drops from $0.04$ to $0.0025$, the root-specific same-label transport cost $D_a$ falls from $0.00310$ to $0.00028$, whereas a fixed equal-weight pooled reference stalls near $0.0069$ (and even the optimal common covariance has a positive limiting floor of $0.005902$).

Second, controlled neural SGD studies evaluate output-logit variance and objective-gap predictions on UCI optical digits (3/8 classification with 64-, 256-, and 1024-parameter $\tanh$ networks) and WDBC (256 parameters), using roots, Hessians, and noise covariances computed independently of the measured trajectories (16 paths per setting, physical exposure 8000):

| Model ($a\lambda_{\max}(H)=0.000625$) | Output Var. Ratio ($B=1$) | Obj. Gap Ratio ($B=1$) | Output Var. Ratio ($B=16$) | Obj. Gap Ratio ($B=16$) | Per-Run MARE ($B=1/16$) |
|---|---|---|---|---|---|
| Digits-256 | $1.012\pm 0.005$ | $1.030\pm 0.005$ | $0.998\pm 0.003$ | $0.997\pm 0.003$ | $3.02\% / 3.25\%$ |
| Digits-1024 | $1.024\pm 0.003$ | $1.027\pm 0.003$ | $0.996\pm 0.005$ | $0.999\pm 0.003$ | $3.69\% / 3.29\%$ |
| WDBC-256 | $1.003\pm 0.003$ | $1.012\pm 0.005$ | $0.997\pm 0.003$ | $1.003\pm 0.004$ | $2.74\% / 2.77\%$ |

On the 64-parameter Digits model at $a\lambda_{\max}(H)=0.000625$, per-run MARE is $6.1\text{--}7.0\%$ (matching stationary OU paths at $5.89\pm 0.19\%$), aggregate MARE drops to $0.9\text{--}2.0\%$, and 4x longer exposure cuts SGD and OU MARE together to $3.0\text{--}3.2\%$ and $3.34\pm 0.10\%$. In a 2D nonlinear finite-sum model ($a=0.005$), variance ratios for $f_2(x)=\tanh(x_1-x_2/2)$ are $1.009\pm 0.007$, $1.003\pm 0.005$, and $0.999\pm 0.005$ for $B=1,4,16$; measured first-order mean coefficients at $a=0.01$ (32 paths) are $-0.05470\pm 0.00429$ and $-0.027249\pm 0.000498$, closely matching the theoretical values $(-0.055598, -0.027255)$. In a nine-root nongradient model at $a=0.005$, median stable root-centered trace ratios are $1.015$ (Gaussian) and $1.010$ ($t_3$).

### Ablation Study
The table below summarizes the covariance-reference comparison (Table 4, output-variance MARE in %, mean $\pm$ SE over 16 runs) and neural augmentation ablation (Table 6, 64-parameter mean logit-variance ratio):

| Ablation / Config | $B=1$ | $B=4$ | $B=16$ | Note |
|---|---|---|---|---|
| Finite sum — Full covariance | $2.32\pm 0.37\%$ | $1.74\pm 0.23\%$ | $1.34\pm 0.26\%$ | Lyapunov full-covariance prediction |
| Finite sum — Diagonal noise | $52.40\pm 0.37\%$ | $51.58\pm 0.36\%$ | $52.36\pm 0.27\%$ | Dropping off-diagonal noise inflates error |
| Finite sum — Isotropic noise | $34.70\pm 0.30\%$ | $34.03\pm 0.30\%$ | $34.79\pm 0.23\%$ | Misspecifies directional noise geometry |
| Neural (small step) — Full covariance | $6.97\pm 0.47\%$ | $6.31\pm 0.36\%$ | $6.09\pm 0.36\%$ | Matches discrete-linear reference ($6.98\%$) |
| Neural (small step) — Diagonal noise | $228.29\pm 4.15\%$ | $233.11\pm 3.50\%$ | $227.63\pm 2.49\%$ | Error increases by over 30x |
| Neural (small step) — Isotropic noise | $184.92\pm 3.49\%$ | $189.61\pm 2.99\%$ | $185.48\pm 2.16\%$ | Error increases by nearly 30x |
| Augmentation ($a_s$) — Tilt + Dither / Neither | $0.986\pm 0.012$ / $0.986\pm 0.012$ | – | $0.985\pm 0.007$ / $0.986\pm 0.007$ | Removing tilt & dither preserves small-step accuracy |
| Augmentation ($a_l$) — Tilt + Dither / Neither | $1.473\pm 0.011$ / $1.502\pm 0.014$ | – | $1.009\pm 0.006$ / $1.008\pm 0.006$ | Large-step, small-batch regime exits linear region |

### Key Findings
- **Full noise covariance is essential**: replacing the full gradient-noise covariance with diagonal or isotropic proxies drives neural small-step MARE from $6.1\text{--}7.0\%$ up to $228\text{--}233\%$ and $185\text{--}190\%$, showing that off-diagonal noise correlations govern output fluctuations.
- **Small-step per-run error is dominated by finite-trajectory sampling variance**: at $a\lambda_{\max}(H)=0.000625$, SGD per-run MARE ($6.1\text{--}7.0\%$) closely tracks exact stationary OU paths on the same save schedule ($5.89\pm 0.19\%$), and quadrupling physical exposure halves both together.
- **Large-step departures stem from landscape nonlinearity rather than discretization**: at $a\lambda_{\max}(H)=0.005$ with $B=1$, neural output variances and objective gaps overshoot predictions by $47.3\%$ and $89.3\%$, yet switching from continuous OU to the exact discrete-linear covariance barely moves MARE ($47.65\%$ to $47.41\%$) and the frozen quadratic loss correction is at most $0.251\%$; increasing batch size to $B=16$ restores ratios to $1.00\text{--}1.01$.

## Highlights & Insights
- **Stationary energy matching resolves the weak-to-moment gap without higher noise moments**: instead of enforcing third or fourth innovation moments to suppress tails, the proof equates discrete stationary descent dissipation with the local OU energy balance, naturally squeezing out hidden quadratic tail mass under bare second-moment assumptions.
- **Actual finite-$a$ weights decouple local geometry from global metastability**: by evaluating $W_2$ against a mixture weighted by each invariant law's own finite-step occupations $w_{a,j}$, the theorem stays valid even when occupation weights oscillate or invariant laws are nonunique, providing a clean modular interface to global large-deviations theory.
- **Transferable spectral-projection and symmetric heavy-tail techniques**: the generalized-eigenspace criterion $P_j^u C_j (P_j^u)^T \neq 0$ (handling defective Jordan blocks) and the symmetry-plus-OU-smoothing argument for $t_3$ noise can be adapted to momentum SGD, proximal SA, and heavy-tailed stochastic control.

## Limitations & Future Work
- **Restricted to finitely many isolated hyperbolic roots**: as noted by the authors, the theory requires discrete equilibria with invertible, non-imaginary-spectrum Jacobians, leaving continuous equilibrium manifolds common in overparameterized deep networks open for future work combining normal moment control with tangential diffusion.
- **Qualitative $W_2$ convergence and stationary-only scope**: the all-root $W_2$ bound is qualitative $o(\sqrt{a})$ (explicit rates are established only for smooth tests under extra moment/Hölder assumptions), and the framework does not yet include finite-time equilibration bounds connecting stationary laws to practical training horizons.
- **Strong global confinement and Lipschitz assumptions**: Assumption 2.1 requires global dissipativity $\langle x, g(x)\rangle \ge \kappa\|x\|^2 - b$ and globally Lipschitz drift (enforced via ridge regularization in the neural experiments), so localizing energy matching for unregularized or super-linearly growing objectives remains an open step.

## Related Work & Insights
- **vs Chen et al. (2022)**: they characterize single-center stationary scaling limits under additive finite-variance noise via integral equations and Gaussian uniqueness; this paper generalizes to multiple hyperbolic roots and state-dependent noise while upgrading weak limits to uniform $W_2$ moment accuracy.
- **vs Dieuleveut et al. (2020) / Wei et al. (2025) / Wang et al. (2026)**: these single-center studies establish moment expansions, convex-set CLT bounds, or stationary $W_1$ rates under strong convexity/contractivity and higher regularity or third/fourth moments; this work drops convexity and higher moments to deliver law-uniform all-root $W_2$ moment accuracy and $O(a)$ mean shifts under finite second moments.
- **vs Yaida (2019) / Liu et al. (2021)**: they derive fluctuation-dissipation covariance and quarter-trace loss relations heuristically around a single minimum; this paper gives rigorous discrete invariant-law proofs, conditional rootwise remainders, and a clear separation between local fluctuations and global occupation weights.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Stationary energy matching solves multi-root moment accuracy and $W_2$ approximation under minimal second-moment assumptions with notable elegance.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly validates root-specific transport, nonlinear mean shifts, heavy-tailed $t_3$ noise, and controlled neural SGD against matched OU references, though neural benchmarks remain small-scale.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, precise theorem statements, and a disciplined split between main text and well-organized proof/experimental appendices.
- Value: ⭐⭐⭐⭐☆ Places local Gaussian moment predictions for constant-step SGD on rigorous multi-equilibrium footing, offering lasting value for optimization theory and uncertainty analysis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[ICLR 2027\] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization](a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)

</div>

<!-- RELATED:END -->
