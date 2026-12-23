---
title: >-
  [Paper Note] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization
description: >-
  [ICLR 2027][Optimization & Theory][Muon] Proves finite Newton–Schulz iterations smooth the discontinuous polar map in Muon, achieving O(rho^-1 eps^-3) nonsmooth nonconvex complexity with O(log(1/eps)) depth via discounted online-to-nonconvex conversion.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Muon
  - Newton–Schulz
  - Nonsmooth Nonconvex Optimization
date: 2026-12-19
content_hash: b1725f08b3648550
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/) for clean math rendering, diagrams, and cross-venue search.

# Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization

**Conference**: ICLR 2027  
**arXiv**: [2608.26288](https://arxiv.org/abs/2608.26288)  
**OpenReview**: [https://openreview.net/forum?id=afc0DiW11W](https://openreview.net/forum?id=afc0DiW11W)  
**Area**: Optimization  
**Keywords**: Muon Optimizer, Newton–Schulz Iteration, Nonsmooth Nonconvex Optimization, Online-to-Nonconvex Conversion, FTRL Regularization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/](https://en.papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/)  

## TL;DR
Using the discounted online-to-nonconvex conversion framework, this paper proves that the finite Newton–Schulz iteration in Muon acts as a Lipschitz smoothing mechanism rather than an approximation error, enabling momentum-based Muon to achieve optimal-order $O(\rho^{-1}\varepsilon^{-3}+\varepsilon^{-2})$ sample complexity in nonsmooth nonconvex optimization with only $O(\log(1/\varepsilon))$ steps, whereas exact-polar Muon may fail to converge.

## Background & Motivation
In large language model (LLM) pretraining, where most trainable parameters are matrices, Muon has emerged as a strong alternative to AdamW, demonstrating substantial efficiency gains in frontier models such as Kimi K2 and GLM-4.5. Ideally, Muon orthogonalizes its gradient momentum $M = U\Sigma V^{\top}$ via the exact polar factor $UV^{\top}$, mapping every positive singular value to one. To avoid expensive singular value decompositions (SVDs), practical implementations approximate this step with a few iterations of an odd matrix polynomial—finite Newton–Schulz. Existing convergence theory for Muon, however, largely assumes smooth objectives and either replaces the loop with the exact polar factor (or an exact linear minimization oracle) or treats finite depth strictly as an approximation error that can only degrade the theoretical guarantee.

Meanwhile, a parallel line of work removes smoothness assumptions via the online-to-nonconvex conversion (O2NC), casting optimizer updates as an online learner whose regret translates into Goldstein-type $(\rho,\varepsilon)$-stationarity. Under this view, exact-polar Muon reduces to Follow-the-Leader (FTL) over the operator-norm ball, which can suffer linear regret; indeed, counterexamples exist where exact-polar Muon fails to converge on nonsmooth convex Lipschitz functions. To establish nonsmooth guarantees, recent algorithms such as Pion and Leon abandon Muon's actual update in favor of stochastic perturbations or hyperbolic smoothing, leaving the finite Newton–Schulz loop completely outside their analysis.

This creates a fundamental gap: is finite Newton–Schulz merely a computational compromise whose truncation error must be controlled, or does it provide a structural benefit that makes nonsmooth convergence possible? **Core idea: view finite Newton–Schulz as a Lipschitz smoothing of the discontinuous polar map that turns Muon into a gradient-based prediction algorithm (GBPA) and FTRL learner with a smoothed spectral potential under discounted O2NC, exposing a depth-controlled penalty–stability tradeoff that yields optimal-order convergence in both nonsmooth and smooth nonconvex optimization at logarithmic depth $q = O(\log(1/\varepsilon))$.**

## Method

### Overall Architecture
The paper studies stochastic nonconvex matrix optimization $\min_{W\in\mathbb{R}^{m\times n}}\mathcal{L}(W)$ (with $r=\min\{m,n\}=m$) without smoothness assumptions, requiring only unbiased stochastic gradients with bounded second moment $\mathbb{E}[\|G\|_{\mathrm{F}}^2\mid W]\le\Gamma^2$, bounded variance $\sigma^2$, and an almost-sure operator-norm bound $\|G_s\|_{\mathrm{op}}\le G_{\mathrm{op}}$. The analysis proceeds through four tightly connected components: discounted O2NC reduces $(\rho,\varepsilon)$-stationarity to discounted online regret; a smoothed spectral potential casts general spectral maps as GBPA updates and decomposes regret directly along the momentum trajectory; a tight characterization of finite Newton–Schulz balances approximation error against update stability at logarithmic depth; and Fenchel duality reveals the implicit FTRL spectral regularizer while generalizing the framework to arbitrary spectral maps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Nonsmooth Nonconvex Objective L(W)<br/>Bounded-Noise Stochastic Gradient Oracle"] --> B["Discounted Online-to-Nonconvex Conversion<br/>Random Segment Query + Discounted Linear Loss"]
    B --> C["Smoothed Spectral Potential & Momentum Regret<br/>GBPA View + Penalty & Stability Terms"]
    C --> D["Penalty–Stability Tradeoff of Finite Newton–Schulz<br/>q = O(log(1/ε)) Balances Δ(h_q) and Lip(h_q)"]
    D --> E["FTRL Dual Regularization Interpretation<br/>Fenchel Conjugate Regularizer + General Maps"]
    E --> F["Stationarity & Sample Complexity<br/>Nonsmooth O(ρ⁻¹ε⁻³) / Smooth O(ε⁻⁴)"]
```

### Key Designs

**1. Discounted Online-to-Nonconvex Conversion: Reducing nonsmooth stationarity to discounted regret**

Standard descent-lemma analyses rely on gradient Lipschitzness and break down on nonsmooth objectives. The paper adopts the discounted O2NC protocol (Algorithm 2), whose discount factor $\beta\in(0,1)$ aligns directly with Muon's momentum decay. At each round, the online learner outputs an increment $X_t$ within the operator-norm ball $\|X_t\|_{\mathrm{op}}\le D$, the outer loop updates $W_t = W_{t-1}+X_t$, and the stochastic gradient $G_t$ is queried at a random point $\widetilde{W}_t = W_{t-1}+u_t X_t$ with $u_t\sim\operatorname{Unif}([0,1])$. By the fundamental theorem of calculus, $\mathcal{L}(W_t)-\mathcal{L}(W_{t-1}) = \mathbb{E}[\langle G_t, X_t\rangle \mid W_{t-1}, X_t]$, reducing function decrease without smoothness to online linear optimization on discounted losses $\ell_t^{[\beta]}(X) = \beta^{-t}\langle G_t, X\rangle$.

After $T$ rounds, the conversion returns a randomized exponentially weighted average iterate $\bar{W}_\tau$, where $\bar{W}_t = \frac{1-\beta}{1-\beta^t}\sum_{s=1}^t\beta^{t-s}\widetilde{W}_s$. Lemma 3.1 bounds the expected nuclear-norm $(\rho,\varepsilon)$-stationarity $\mathbb{E}[\|\nabla\mathcal{L}(\bar{W}_\tau)\|_*^{[\rho]}]$ purely in terms of the initial suboptimality, oracle noise, and the learner's expected discounted regret $\mathbb{E}[\operatorname{Reg}_t^{[\beta]}(1)]$. Under this reduction, exact-polar Muon coincides with FTL on $\ell_s^{[\beta]}$ and lacks sublinear regret, whereas any smoothed spectral update with sublinear discounted regret immediately inherits a nonsmooth stationarity guarantee.

**2. Smoothed Spectral Potential & Momentum Regret: Bounding discounted regret directly along the momentum sequence**

To analyze Muon alongside broader spectral updates, the paper studies online learners of the form $X_t^h = -D\mathcal{H}_h(M_{t-1}/C_t)$, where $h:[0,\infty)\to[0,1]$ is continuous, nondecreasing, vanishes at zero, and has finite Lipschitz constant $\operatorname{Lip}(h)$ and polar approximation error $\Delta(h)=\int_0^\infty (1-h(u))\,\mathrm{d}u < \infty$. Lemma 4.3 shows that this update is an exact gradient-based prediction algorithm (GBPA), $X_t^h = -D\nabla\widetilde{\Phi}_{h,C_t}(M_{t-1})$, driven by the convex, continuously differentiable smoothed spectral potential

$$\widetilde{\Phi}_{h,C}(M) \coloneqq C \sum_{i=1}^{r} \phi_h\!\left(\frac{\sigma_i(M)}{C}\right), \qquad \phi_h(x) \coloneqq \int_0^x h(u)\,\mathrm{d}u,$$

which smooths the base nuclear-norm potential $\Phi(M)=\|M\|_*$. Departing from prior GBPA analyses that decompose regret via cumulative gradients, Lemma 4.4 expands discounted regret directly along the momentum trajectory $M_t = \beta M_{t-1} + (1-\beta)G_t$. Whenever the normalization scale satisfies $C_{s+1}\ge\beta C_s$, the potential-variation term is nonpositive (Lemma 4.7), yielding a clean penalty–stability bound (Theorem 4.2): a penalty term $rC_t\Delta(h)/(1-\beta)$ measuring proximity to the nuclear norm, and a stability term summing Bregman divergences $B_{\widetilde{\Phi}_{h,C_s}}(M_s\|M_{s-1})$.

Decomposing in momentum space serves both regimes cleanly. In the nonsmooth setting, the $(\operatorname{Lip}(h)/C)$-Lipschitzness of $\nabla\widetilde{\Phi}_{h,C}$ in Frobenius norm (Lemma 4.6) immediately bounds the stability term by $2\Gamma^2\operatorname{Lip}(h)/C$. In the operator-norm smooth setting, retaining the exact Bregman-divergence form lets the analysis exploit shrinking consecutive gradient differences, recovering the optimal $O(\varepsilon^{-2})$ deterministic complexity.

**3. Penalty–Stability Tradeoff of Finite Newton–Schulz: Achieving optimal rates at logarithmic depth**

For Muon's standard degree-five Newton–Schulz polynomial $f(x)=\frac{15}{8}x-\frac{5}{4}x^3+\frac{3}{8}x^5$ (the $\kappa=2$ Taylor truncation of $\lambda^{-1/2}$ around $\lambda=1$), running $q$ iterations applies the $q$-fold composition $h_q = f^{\circ q}$ to normalized singular values in $[0,1]$, with origin slope $A = f'(0) = \frac{15}{8}$. With constant normalization $C_t = G_{\mathrm{op}}$, all singular values of $M_t/G_{\mathrm{op}}$ stay in $[0,1]$, so Algorithm 1 matches the spectral-map learner exactly.

The paper's key technical result (Lemma 5.2, extended to arbitrary Taylor order $\kappa\ge 1$ in Lemma D.1) establishes exact geometric scaling in the depth $q$ for both competing quantities:

$$\operatorname{Lip}(h_q) = A^q, \qquad \frac{1}{2A^q} \le \Delta(h_q) \le \frac{1}{A^q+1} \le \frac{1}{A^q}, \qquad A = \frac{15}{8}.$$

Increasing $q$ shrinks the polar approximation error $\Delta(h_q)$ geometrically as $A^{-q}$, but simultaneously amplifies the Lipschitz constant $\operatorname{Lip}(h_q)$ as $A^q$. In the exact-polar limit $q\to\infty$, the stability term blows up, explaining mathematically why exact-polar Muon can oscillate indefinitely on nonsmooth objectives. Balancing the two terms in Theorem 4.2 at the logarithmic depth $q = \lceil\log_A(G_{\mathrm{op}}\sqrt{r}/(\Gamma\sqrt{1-\beta}))\rceil$ yields the sublinear discounted regret bound $(1+2A)D\Gamma\sqrt{r/(1-\beta)}$ (Theorem 5.1), aligning closely with the empirical fact that a handful of Newton–Schulz steps suffice in LLM pretraining.

**4. FTRL Dual Regularization Interpretation: Revealing the implicit spectral regularizer and universal lower bound**

By Fenchel duality for unitarily invariant functions, Theorem 5.7 proves that finite-depth Muon is equivalent to Follow-the-Regularized-Leader (FTRL) on the discounted linear losses:

$$X_t^{h_q} \in \arg\min_{\|X\|_{\mathrm{op}}\le D}\left\{\left\langle \sum_{s=1}^{t-1}\beta^{-s}G_s,\, X\right\rangle + \frac{R_{h_q,C_t}(X)}{(1-\beta)\beta^{t-1}}\right\}, \qquad R_{h_q,C}(X) = D C \sum_{i=1}^{r}\phi_{h_q}^{*}\!\left(\frac{\sigma_i(X)}{D}\right),$$

where the scalar conjugate satisfies $\phi_{h_q}^*(a) = \int_0^a h_q^{-1}(v)\,\mathrm{d}v$ for $a\in[0,1]$ and peaks at $\phi_{h_q}^*(1)=\Delta(h_q)$. Depth $q$ thus acts directly as a regularization knob: at $q=0$, the regularizer is the Euclidean quadratic $(C_t/2D)\|X\|_{\mathrm{F}}^2$ on the ball; as $q$ increases, it decreases pointwise and vanishes as $q\to\infty$, collapsing back into unstable FTL. Furthermore, Appendix F proves that every spectral map satisfying Assumption 4.1 obeys the intrinsic lower bound $\Delta(h)\ge 1/(2\operatorname{Lip}(h))$, meaning finite Newton–Schulz achieves the optimal approximation–stability frontier up to a factor of two, and the same theory immediately covers explicit smooth polar relaxations such as $\widetilde{h}_a(x)=ax/\sqrt{1+a^2x^2}$.

### Loss & Training
With fixed normalization $C_t \equiv G_{\mathrm{op}}$, **nonsmooth nonconvex optimization** (Theorem 5.3) sets $B_{\mathrm{NS}} = \sqrt{r}((1+2A)\Gamma+\sigma)$, $1-\beta = \min\{1/9,\, (\varepsilon/3B_{\mathrm{NS}})^2\}$, $D = (1-\beta)\rho/(4\beta)$, and $q = \lceil\log_A\max\{1,\, 3B_{\mathrm{NS}}G_{\mathrm{op}}\sqrt{r}/(\Gamma\varepsilon)\}\rceil$, reaching $(\rho,\varepsilon)$-stationarity in $T = O(\max\{\Delta_{\mathcal{L}}r(\Gamma+\sigma)^2/(\rho\varepsilon^3),\, r(\Gamma+\sigma)^2/\varepsilon^2\})$ stochastic gradient evaluations. For **operator-norm $L_{\mathrm{op}}$-smooth nonconvex objectives** (Theorem 5.6), setting $1-\beta = \min\{1/2,\, \varepsilon^2/(144r\sigma^2)\}$, $D = (1-\beta)\varepsilon/(48\beta L_{\mathrm{op}})$, and $q = \lceil\log_A\max\{1,\, 12rG_{\mathrm{op}}/\varepsilon\}\rceil$ converts $(\rho,\varepsilon)$-stationarity via Lemma 5.5 into standard nuclear-norm stationarity $\mathbb{E}[\|\nabla\mathcal{L}(\bar{W}_\tau)\|_*]\le\varepsilon$.

## Key Experimental Results

### Main Results
As a theory-first paper, Appendix A systematically compares the paper's gradient-oracle complexities against prior nonsmooth and smooth guarantees for Muon and related spectral optimizers. The first table compares **nonsmooth nonconvex** complexity under $(\rho,\varepsilon)$-stationarity ($r=m$, $\nu=(n/(n-r-1))^{1/4}$, NS = Newton–Schulz):

| Method / Reference | Smoothing | Polar Computation | Gradient-Oracle Complexity |
|---|---|---|---|
| Exact-polar Muon | None | Exact polar | Not covered by discounted O2NC |
| Pion (Jiang et al., 2026a) | Gaussian perturbation | Exact polar (multi-sample MC) | $O\big(\max\{\frac{\nu^2\|Q\|_*^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{\nu^2\|Q\|_*^2}{\varepsilon^2},\, \frac{\nu r G}{\varepsilon}\}\big)$ |
| Leon (Jiang et al., 2026a) | Hyperbolic smoothing | Exact polar | $O\big(\max\{\frac{\|Q\|_*^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{\|Q\|_*^2}{\varepsilon^2},\, \frac{r G}{\varepsilon}\}\big)$ |
| **Ours (Theorem 5.3)** | **Finite NS** | **$q = O(\log(1/\varepsilon))$ NS steps** | **$O\big(\max\{\frac{r(\Gamma+\sigma)^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{r(\Gamma+\sigma)^2}{\varepsilon^2}\}\big)$** |

The second table compares **smooth nonconvex** complexity specialized to operator-norm smoothness and nuclear-norm stationarity (single-sample variance $\sigma^2$ in the stochastic column; $\delta<1$ is the uniform additive LMO error; $\chi_q=(1-\varepsilon_q)^{-1}$ is the NS error factor in Kim & Oh):

| Reference | Deterministic | Stochastic | Polar Computation |
|---|---|---|---|
| Kovalev (2025) | $O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{\sqrt{r}\sigma}{\varepsilon},\, \frac{r^{3/2}\sigma^3}{\varepsilon^3},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | Exact polar |
| Shen et al. (2026) | $O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{r^2\sigma^4}{L_{\mathrm{op}}\Delta_{\mathcal{L}}\varepsilon^2},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | Exact polar |
| Shulgin et al. (2026a) | $O\big(\frac{(1+\delta)^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{(1-\delta)^2\varepsilon^2}\big)$ | $O\big(\frac{(1+\delta)r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{(1-\delta)^4\varepsilon^4}\big)$ | Inexact LMO |
| Kim & Oh (2026) | $O\big(\frac{\chi_q^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{\chi_q^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{\chi_q^2 r^2\sigma^2}{\varepsilon^2},\, \frac{\chi_q^4 r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | Finite NS |
| **Ours (Theorem 5.6)** | **$O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$** | **$O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{r\sigma^2}{\varepsilon^2},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$** | **Finite NS** |

### Ablation Study
Appendix G tests the depth-controlled penalty–stability tradeoff on a synthetic anisotropic nonsmooth nonconvex objective $\mathcal{L}(W) = \frac{1}{N}\sum_{k=1}^N \psi(\langle J_k, W\rangle)$ with $\psi(z)=|z|(1-a\cos(\omega z))$, $d=20, N=100, a=0.9, \omega=3$, and $J_k=SZ_kS$ where $s_i=10^{-(i-1)/(d-1)}$. All methods evaluate subgradients directly at the current iterate with $\beta=0.9$ and learning rates $\{0.01, 0.05\}$ ($G_{\mathrm{op}}=3.2$ for Muon NS):

| Config | Theoretical Profile ($\Delta(h_q)$ / $\operatorname{Lip}(h_q)$) | Observed Behavior at Large Step Size ($\text{lr}=0.05$) |
|---|---|---|
| Muon (NS, $q=0$) | $\Delta=0.5$, $\operatorname{Lip}=1$ (normalized momentum) | Stable but slow, requiring far more gradient evaluations for comparable loss reduction |
| **Muon (NS, $q=2, 5$)** | **Intermediate depth balancing penalty and stability** | **Avoids both failure modes: descends rapidly, stays stable, and is fast in wall-clock time** |
| Muon (NS, $q=10$) | Very small $\Delta$, large $\operatorname{Lip}=(15/8)^{10}\approx 533$ | Exhibits instability and fluctuates persistently around a high loss value |
| Muon (SVD, exact polar) | $\Delta=0$, $\operatorname{Lip}=\infty$ (discontinuous) | Like $q=10$, fluctuates around a high loss value without stabilizing |
| Pion / Leon | 10-sample Gaussian perturbation / hyperbolic smoothing | Both remain stable, though Pion is markedly slower in wall-clock time due to repeated polar evaluations |

### Key Findings
- **Intermediate depths ($q\in\{2,5\}$) validate the penalty–stability tradeoff**: Too shallow ($q=0$) forfeits the spectral preconditioning benefit and progresses slowly, whereas too deep ($q=10$ or exact SVD) triggers large-step instability due to exploding update Lipschitzness; intermediate finite depths combine fast descent with stability.
- **Optimal-order rates across both nonsmooth and smooth settings**: Beyond matching Pion and Leon's $O(\rho^{-1}\varepsilon^{-3})$ leading term without extra perturbations or SVDs, the smooth guarantee removes the $\chi_q$ factor from Kim & Oh (2026) and sharpens the middle stochastic term from $r^2\sigma^2/\varepsilon^2$ to $r\sigma^2/\varepsilon^2$.
- **Logarithmic depth scaling**: Requiring only $q=O(\log(1/\varepsilon))$ steps provides a principled theoretical explanation for why Muon works reliably in practice with just a few Newton–Schulz iterations.

## Highlights & Insights
- **Reframing truncation error as implicit smoothing**: Prior analyses treated finite Newton–Schulz exclusively as an approximation error relative to the ideal polar factor; reinterpreting it through GBPA and FTRL duality turns the finite loop into the exact smoothing mechanism needed for nonsmooth convergence.
- **Momentum-space Bregman regret decomposition**: Expanding discounted regret directly along the momentum sequence $M_t$ rather than cumulative gradients allows a single proof template to yield both the tightest nonsmooth $\operatorname{Lip}(h)$ stability bound and the optimal $O(\varepsilon^{-2})$ deterministic smooth rate.
- **Universal Pareto frontier for spectral maps**: Establishing $\Delta(h)\cdot\operatorname{Lip}(h)\ge 1/2$ for all valid spectral maps shows that degree-five Newton–Schulz is within a factor of two of the theoretical optimum and supplies a ready-made convergence criterion for designing future spectral optimizers.

## Limitations & Future Work
- **Gaps to deployed Muon**: The theory assumes a fixed, known normalization constant $C_t \equiv G_{\mathrm{op}}$, whereas practical Muon normalizes dynamically (e.g., by the momentum Frobenius norm), which can violate $C_{s+1}\ge\beta C_s$. It also analyzes classical Taylor-truncated coefficients ($15/8, -5/4, 3/8$) rather than Jordan et al.'s empirically tuned quintic, and uses O2NC's random-segment gradient queries instead of current-iterate queries.
- **Strong oracle assumptions and limited empirical scale**: The bounds require an almost-sure operator-norm bound $\|G_s\|_{\mathrm{op}}\le G_{\mathrm{op}}$, which is restrictive under heavy-tailed noise; numerical experiments are confined to a $20\times 20$ synthetic nonsmooth problem rather than neural network or LLM pretraining workloads.
- **Concrete future directions**: Extending the analysis to adaptive or clipped dynamic normalization that preserves the scale condition, non-monotone tuned polynomial schedules (such as Polar Express), and derandomized single-point gradient evaluation would close the remaining gap to deployed Muon.

## Related Work & Insights
- **vs Jiang et al. (2026a) (Pion / Leon)**: Both works use discounted O2NC to prove $(\rho,\varepsilon)$-stationarity for matrix optimizers, but Pion and Leon replace exact-polar Muon's unstable FTL update with Gaussian perturbations or hyperbolic smoothing; this paper keeps Muon's finite Newton–Schulz update intact and proves it inherently supplies the required smoothing without SVDs or multi-sample overhead.
- **vs Kim & Oh (2026) / Shulgin et al. (2026a)**: While these works incorporate finite Newton–Schulz or inexact LMOs under smoothness, they treat finite depth as an error ($\chi_q$ or uniform $\delta<1$) that strictly worsens bounds and cannot handle nonsmooth objectives; this paper balances penalty against stability to unlock nonsmooth guarantees while eliminating $\chi_q$ and improving the rank dependence of the middle stochastic term in smooth optimization.
- **vs Parshakova et al. (2026)**: Their counterexamples showing that exact-polar Muon can fail to converge on nonsmooth convex Lipschitz functions highlight the hazard of the discontinuous polar map; this paper completes the picture by showing how finite Newton–Schulz resolves that discontinuity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Flips the prevailing view of finite Newton–Schulz from an unavoidable approximation error to an essential smoothing and FTRL regularization mechanism for nonsmooth convergence.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Strong theoretical complexity comparisons and a clean synthetic depth ablation validating the tradeoff, though lacking neural network or LLM-scale experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear structure, crisp proofs, and seamless progression from general spectral maps to Newton–Schulz, FTRL duality, and universal lower bounds.
- Value: ⭐⭐⭐⭐☆ Fills a major theoretical gap for one of the most influential modern LLM optimizers while contributing reusable analytical tools for general spectral-map methods.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[ICLR 2027\] Predictive Dual Smoothing for Column Generation](predictive_dual_smoothing_for_column_generation.md)
- [\[ICLR 2026\] Convergence of Muon with Newton-Schulz](../../ICLR2026/optimization/convergence_of_muon_with_newton-schulz.md)
- [\[ICLR 2027\] Riemannian Newton Methods with Statistical Inference](riemannian_newton_methods_with_statistical_inference.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)

</div>

<!-- RELATED:END -->
