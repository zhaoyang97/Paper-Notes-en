---
title: >-
  [Paper Note] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent
description: >-
  [ICLR 2027][Reinforcement Learning][Discounted Online Mirror Descent] DOMD-GLB achieves constant per-round computation and memory for nonstationary generalized linear bandits with tight dynamic regret in drifting and piecewise-stationary settings.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Nonstationary Generalized Linear Bandits
  - Discounted Online Mirror Descent
  - Dynamic Regret
date: 2026-12-19
content_hash: 709d57c81cfe741c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/) for clean math rendering, diagrams, and cross-venue search.

# Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent

**Conference**: ICLR 2027  
**arXiv**: [2605.25590](https://arxiv.org/abs/2605.25590)  
**OpenReview**: [https://openreview.net/forum?id=qw8TdVXsvc](https://openreview.net/forum?id=qw8TdVXsvc)  
**Area**: Reinforcement Learning  
**Keywords**: Nonstationary Generalized Linear Bandits, Discounted Online Mirror Descent, Dynamic Regret, Confidence Set, Constant-Time Update  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/](https://en.papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/)  

## TL;DR
This paper proposes DOMD-GLB, a discounted online mirror descent algorithm for nonstationary generalized linear bandits (GLBs) that achieves $\mathcal{O}(d^3)$ computation and $\mathcal{O}(d^2)$ memory per round (independent of $t$) while proving dynamic regret bounds of $\widetilde{\mathcal{O}}(c_{\mu}^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ in drifting environments and $\widetilde{\mathcal{O}}(c_{\mu}^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ in piecewise-stationary environments.

## Background & Motivation
Nonstationary generalized linear bandits (GLBs) model sequential decision-making where expected rewards are governed by a nonlinear link function $\mu(x_t^\top \theta_t^\star)$, while both the unknown reward parameter $\theta_t^\star$ and the feasible contextual action set $\mathcal{X}_t$ evolve over time. This setting captures linear, Bernoulli, and binomial reward models across recommendation systems and dynamic pricing. Existing algorithms rely almost exclusively on maximum-likelihood estimation (MLE) combined with sliding windows, restarts (e.g., RestartGLB, MASTER + GLM-UCB), or exponential discounting (e.g., D-GLUCB, BVD-GLM-UCB, SC-D-GLUCB, SCB-WeightUCB). Because MLE must repeatedly re-optimize over retained historical observations, per-round computation and memory grow with the round index $t$, window size $\tau = \mathcal{O}(T^{2/3})$, or restart period; moreover, several discounted MLE methods require a non-convex projection step that lacks a polynomial-time guarantee.

In stationary GLBs, recent work (GLB-OMD) showed that online mirror descent (OMD) enables one-pass parameter estimation with constant per-round cost while matching statistically efficient MLE confidence guarantees. Extending OMD to nonstationary discounted GLBs, however, breaks the stationary analysis in three fundamental ways. First, additively accumulated Hessians do not downweight stale curvature, requiring a properly aged discounted mirror-descent geometry. Second, stationary OMD relies on a mix-loss supermartingale and Ville's inequality for anytime concentration, whereas the discounted recursion $S_{t+1} = \gamma S_t + Z_t$ is no longer a supermartingale. Third, because the comparator $\theta_t^\star$ changes over time, DOMD introduces a loss-space drift term $\ell_s(\theta_t^\star) - \ell_s(\theta_s^\star)$ that cannot be isolated as an explicit parameter-bias term as in weighted MLE analyses.

To bridge this gap between statistical sharpness and computational efficiency, the authors design a discounted online mirror descent framework tailored to forgetting along with new concentration and drift-control tools. **Core idea: define a one-pass second-order surrogate OMD update using a one-step-aged pre-update discounted curvature matrix $A_t$ to replace global weighted MLE and non-convex projections with $\mathcal{O}(1)$ (in $t$) cost, backed by a fixed-time conditional Jensen concentration bound and loss-space drift control yielding a $1/c_\mu$-free confidence radius.**

## Method

### Overall Architecture
At each round $t \in [T]$, DOMD-GLB maintains only the current parameter estimate $\theta_t \in \Theta$ and the post-update discounted curvature matrix $H_t \in \mathbb{R}^{d \times d}$, storing no historical observations. Each round begins by aging $H_t$ by one factor of $\gamma$ to form the pre-update curvature matrix $A_t$, then selects an action $x_t \in \mathcal{X}_t$ via a computable UCB rule that avoids both $1/c_\mu$ inflation and prior knowledge of the variation budget. Upon observing reward $r_t$, the algorithm performs a single-step convex quadratic update on the local second-order surrogate of the current negative log-likelihood under the $A_t$-geometry to obtain $\theta_{t+1}$, and updates $H_{t+1}$ with a rank-one curvature addition. The same procedure applies uniformly to both drifting and piecewise-stationary environments, certified by a discounted mix-loss and loss-space drift confidence analysis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Current State (θ_t, H_t)<br/>& Time-Varying Action Set X_t"] --> A["Pre-Update Discounted Curvature Matrix<br/>A_t = γH_t + (1-γ)λI_d"]
    A --> B["Drift-Free UCB Action Selection<br/>Select optimistic action x_t"]
    B -->|Observe reward r_t| C["Second-Order Surrogate DOMD Update<br/>One-pass convex update for θ_{t+1} & H_{t+1}"]
    C --> D["Discounted Mix-Loss & Loss-Space Drift Analysis<br/>Certify θ_{t+1}^* ∈ C_{t+1}(δ) & calibrate β_{t+1}(δ)"]
    D -->|Proceed to round t+1| In
```

### Key Designs

**1. Pre-Update Discounted Curvature Matrix: Constructing the exact exponential forgetting geometry**

In stationary OMD, historical Hessians are summed uniformly because all past samples come from the same parameter. Under nonstationarity, outdated curvature must be exponentially forgotten. DOMD-GLB maintains the post-update matrix $H_t = \lambda I_d + \sum_{s=1}^{t-1} \gamma^{t-1-s} \nabla^2 \ell_s(\theta_{s+1})$ and forms a pre-update matrix before each round-$t$ update:

$$A_t := \gamma H_t + (1 - \gamma)\lambda I_d = \lambda I_d + \sum_{s=1}^{t-1} \gamma^{t-s} \nabla^2 \ell_s(\theta_{s+1})$$

Using $A_t$ rather than $H_t$ as the proximal geometry is essential in the discounted setting: every past curvature term from round $s$ enters round $t$ with weight $\gamma^{t-s}$ instead of $\gamma^{t-1-s}$, while the regularization floor $\lambda I_d$ is preserved. After updating the parameter, a single rank-one update $H_{t+1} = A_t + \nabla^2 \ell_t(\theta_{t+1})$ advances the curvature matrix recursively without revisiting past samples.

**2. Drift-Free UCB Action Selection: Implementable exploration without $1/c_\mu$ blow-up**

The theoretical confidence ellipsoid $\mathcal{C}_t(\delta) = \{\theta \in \mathbb{R}^d : \|\theta - \theta_t\|_{H_t} \le \beta_t(\delta) + \iota \mathcal{V}_t\}$ contains the unknown nonstationary drift term $\mathcal{V}_t$, making exact optimism over $\mathcal{C}_t(\delta)$ unimplementable. DOMD-GLB therefore selects actions using only the computable statistical radius $\beta_t(\delta)$:

$$x_t \in \mathop{\mathrm{argmax}}_{x \in \mathcal{X}_t} \left\{ x^\top \theta_t + \beta_t(\delta)\|x\|_{H_t^{-1}} \right\}$$

Crucially, $\beta_t(\delta)$ has no explicit dependence on $1/c_\mu$ (which can grow as $\mathcal{O}(e^S)$), avoiding the overly conservative exploration bonuses seen in methods such as SCB-PW-WeightUCB whose bonus scales with $c_\mu^{-1/2}$. The unknown drift term $\iota \mathcal{V}_t$ appears only in the regret proof, enabling the exact same rule to operate in both drifting and piecewise-stationary settings without knowing the nonstationarity type.

**3. Second-Order Surrogate DOMD Update: Constant-cost replacement for global MLE and non-convex projection**

To eliminate repeated optimization over historical data and non-convex projections, DOMD-GLB approximates the round-$t$ negative log-likelihood $\ell_t(\theta) = (m(x_t^\top \theta) - r_t x_t^\top \theta)/g(\tau)$ by its local quadratic surrogate $\widetilde{\ell}_t(\theta)$ and solves a single constrained convex quadratic problem over $\Theta = \{\theta : \|\theta\|_2 \le S\}$:

$$\theta_{t+1} \in \mathop{\mathrm{argmin}}_{\theta \in \Theta} \left\{ \langle \nabla \ell_t(\theta_t), \theta - \theta_t \rangle + \frac{1}{2}\|\theta - \theta_t\|_{\nabla^2 \ell_t(\theta_t) + \eta^{-1} A_t}^2 \right\}, \quad \eta := 1 + RS$$

Retaining the local Hessian $\nabla^2 \ell_t(\theta_t)$ captures the nonlinear GLM curvature (which automatically satisfies self-concordance $|\mu''(z)| \le R\mu'(z)$ under bounded rewards $r_t \in [0, R]$), while the recursive structure depends solely on the current sample and $(\theta_t, H_t)$. Each round requires only $\mathcal{O}(d^3)$ computation and $\mathcal{O}(d^2)$ memory, completely independent of $t$.

**4. Discounted Mix-Loss & Loss-Space Drift Analysis: Establishing the nonstationary DOMD confidence bound**

To prove Theorem 5 ($\Pr[\forall t \ge 2, \theta_t^\star \in \mathcal{C}_t(\delta)] \ge 1-\delta$), the authors first reduce $\|\theta_t - \theta_t^\star\|_{H_t}^2$ to discounted inverse regret and decompose it via the Gaussian mix loss $m_s(\Pi_s)$ ($\Pi_s = \mathcal{N}(\theta_s, \alpha A_s^{-1})$, $\alpha = 3\eta/2$) into a concentration term, a mix-loss gap term, and a loss-drift term. Because the discounted exponential process $e^{S_t}$ is not a supermartingale, Ville's inequality fails; instead, for each fixed $t$, the concavity of $x \mapsto x^{w_{s,t}}$ ($w_{s,t} = \gamma^{t-1-s} \in (0,1]$) and conditional Jensen's inequality yield $\mathbb{E}[e^{\sum_{s=1}^{t-1} w_{s,t} Z_s}] \le 1$, followed by Markov's inequality and a union bound with $\delta_t = 6\delta/(\pi^2 t^2)$. For the loss-drift term $\sum_{s=1}^{t-1} \gamma^{t-1-s}(\ell_s(\theta_t^\star) - \ell_s(\theta_s^\star))$, the proof splits it in loss space into a deterministic smoothness term and a predictable stochastic noise term (under exogenous drift), controlling both via a discounted Hoeffding-Chernoff bound and Young's inequality in terms of $\mathcal{V}_t = \sum_{p=1}^{t-1} \gamma^{(t-1-p)/2}\sqrt{(1-\gamma^p)/(1-\gamma)}\|\theta_{p+1}^\star - \theta_p^\star\|_2$.

### Loss & Training
Each round uses the canonical exponential-family negative log-likelihood $\ell_t(\theta) = (m(x_t^\top \theta) - r_t x_t^\top \theta)/g(\tau)$ with link derivative $c_\mu \le \mu'(z) \le k_\mu$, rewards $r_t \in [0, R]$, and actions $\|x\|_2 \le 1$. Theoretical hyperparameters are set as $\eta = 1 + RS$, $\alpha = 3\eta/2$, and $\lambda = \max\{6\eta R k_\mu S / g(\tau),\, 32\alpha d R^2 / 7,\, c_\mu / g(\tau)\}$. To guarantee admissibility $\gamma \in [1/T, 1)$ across all nonstationarity regimes, the discount factor is explicitly clipped: $\gamma = 1 - \min\{1 - 1/T, \max\{1/T, \sqrt{\sqrt{k_\mu} P_T / (dT)}\}\}$ in drifting settings, and $\gamma = 1 - \min\{1 - 1/T, \max\{1/T, (\Gamma_T \sqrt{c_\mu} / (k_\mu d T))^{2/3}\}\}$ in piecewise-stationary settings.

## Key Experimental Results

### Main Results
The table below summarizes Table 1 of the paper, comparing dynamic regret bounds, per-round computation, and memory complexity (dependence on $t$ only; SC denotes an explicit self-concordance assumption, Varying allows time-varying action sets, Fixed assumes a fixed action set, and Fixed$^*$ denotes a fixed-set result whose analysis appears to extend directly to varying sets):

| Setting | Method | Algorithm Type | Assumptions | Dynamic Regret | Comput. per Round | Memory |
|---------|--------|----------------|-------------|----------------|-------------------|--------|
| Drifting | RestartGLB (Zhao et al., 2020) | Restart + MLE | Sub-Gaussian + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{2/3}P_T^{1/3}T^{2/3})^\ddagger$ | $\mathcal{O}(T^{2/3})$ | $\mathcal{O}(T^{2/3})$ |
| Drifting | BVD-GLM-UCB (Faury et al., 2021) | Discount + MLE | Bounded + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{9/10}P_T^{1/5}T^{4/5})$ | No poly-time guar. | $\mathcal{O}(t)$ |
| Drifting | MASTER + GLM-UCB (Wei & Luo, 2021) | Restart + MLE | Bounded + Fixed | $\widetilde{\mathcal{O}}(c_\mu^{-1}d P_T^{1/3}T^{2/3})$ | No poly-time guar. | $\mathcal{O}(t\log t)$ |
| Drifting | GLB-WeightUCB (Wang et al., 2023) | Discount + MLE | Sub-Gaussian + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-3/4}d^{3/4}P_T^{1/4}T^{3/4})$ | No poly-time guar. | $\mathcal{O}(t)$ |
| Drifting | SCB-WeightUCB (Wang et al., 2023) | Discount + MLE | Bounded + SC + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ | No poly-time guar. | $\mathcal{O}(t)$ |
| Drifting | **DOMD-GLB (Ours, Theorem 6)** | **Discount + OMD** | **Bounded + Varying** | **$\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$** | **$\mathcal{O}(1)$** | **$\mathcal{O}(1)$** |
| Piecewise-Stat. | D-GLUCB (Russac et al., 2020) | Discount + MLE | Bounded + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | No poly-time guar. | $\mathcal{O}(t)$ |
| Piecewise-Stat. | MASTER + GLM-UCB (Wei & Luo, 2021) | Restart + MLE | Bounded + Fixed | $\widetilde{\mathcal{O}}(c_\mu^{-1}d\sqrt{\Gamma_T T})$ | No poly-time guar. | $\mathcal{O}(t\log t)$ |
| Piecewise-Stat. | SC-D-GLUCB (Russac et al., 2021) | Discount + MLE | Bounded + SC + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | $\mathcal{O}(t)$ | $\mathcal{O}(t)$ |
| Piecewise-Stat. | SCB-PW-WeightUCB (Wang et al., 2023) | Discount + MLE | Bounded + SC + Fixed$^*$ | $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | No poly-time guar. | $\mathcal{O}(t)$ |
| Piecewise-Stat. | **DOMD-GLB (Ours, Theorem 7)** | **Discount + OMD** | **Bounded + Varying** | **$\widetilde{\mathcal{O}}(c_\mu^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$** | **$\mathcal{O}(1)$** | **$\mathcal{O}(1)$** |

> Note: $\ddagger$ indicates that the original RestartGLB analysis contains a technical flaw; the corrected linear-bandit analysis (Zhao & Zhang, 2021) yields $\widetilde{\mathcal{O}}(d^{7/8}P_T^{1/4}T^{3/4})$ without a corrected GLB guarantee.

### Ablation Study
Section 5 evaluates Bernoulli logistic bandits ($T=5000, d=5, N=30$, averaged over 20 seeds with theoretical confidence radii scaled by $1/5$) across $S \in \{1.0, 3.0\}$ (presented as curves in Figure 1 without a raw numerical table), alongside the three-regime analysis induced by explicit clipping of $\gamma$ in Theorems 6 and 7:

| Analysis Dimension | Config / Regime | Theoretical or Empirical Outcome | Note |
|--------------------|-----------------|----------------------------------|------|
| Drifting simulation (Fig. 1) | $\theta_t^\star$ rotates around a circle of radius $S \in \{1.0, 3.0\}$ ($P_T \le 2S\pi$) | Lowest cumulative regret and flat per-round runtime for DOMD-GLB | Compared against GLB-OMD, RestartGLB, MASTER+GLM-UCB, BVD-GLM-UCB, SCB-WeightUCB (PGD used to approximate non-convex projections) |
| Piecewise-stationary simulation (Fig. 1) | Sign flip $\theta \leftarrow -\theta$ at $t = T/2$ ($\Gamma_T = 1$) | DOMD-GLB outperforms all baselines in both regret and runtime | Compared against GLB-OMD, D-GLUCB, MASTER+GLM-UCB, SC-D-GLUCB, SCB-PW-WeightUCB |
| Drifting three-regime bound (Thm. 6) | Small / Intermediate / Large $P_T$ | $\widetilde{\mathcal{O}}(\frac{k_\mu}{\sqrt{c_\mu}}d\sqrt{T})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{9/8}}{\sqrt{c_\mu}}d^{3/4}P_T^{1/4}T^{3/4})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{3/2}}{\sqrt{c_\mu}}P_T)$ | Explicit clipping $\gamma \in [1/T, 1)$ keeps tuning feasible across all regimes |
| Piecewise-stationary bound (Thm. 7) | Small / Intermediate / Large $\Gamma_T$ | $\widetilde{\mathcal{O}}(\frac{k_\mu}{\sqrt{c_\mu}}d\sqrt{T})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{2/3}}{c_\mu^{1/3}}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ / $\widetilde{\mathcal{O}}(\Gamma_T)$ | Recovers the stationary $\widetilde{\mathcal{O}}(d\sqrt{T})$ rate when $\Gamma_T$ is negligible |

### Key Findings
- **Superior empirical regret even against tighter theoretical bounds**: Although SCB-PW-WeightUCB enjoys a $c_\mu^{-1/3}$-tighter theoretical bound in piecewise-stationary environments, DOMD-GLB achieves lower empirical regret because SCB-PW-WeightUCB's exploration bonus scales conservatively with $c_\mu^{-1/2}$, whereas DOMD-GLB's $\beta_t(\delta)$ has no $1/c_\mu$ dependence.
- **Verified constant per-round runtime**: Across $T=5000$ rounds, DOMD-GLB maintains a flat per-round computation time, whereas weighted MLE and restart baselines—especially those relying on projected gradient descent for non-convex projections—incur substantially higher and growing overhead.
- **MASTER struggles under time-varying action sets**: MASTER + GLM-UCB suffers nearly linear regret in all tested settings, reflecting both its lack of theoretical coverage for time-varying action sets and the practical overhead of black-box adaptive restarts.
- **Self-concordance is automatically implied by bounded rewards**: By Proposition 3 (Sawarni et al., 2024), any GLM supported on $[0, R]$ automatically satisfies $|\mu''(z)| \le R\mu'(z)$, rendering the additional self-concordance assumption imposed in prior bounded-reward analyses redundant.

## Highlights & Insights
- **Exact distinction between pre-update $A_t$ and post-update $H_t$**: Aging the curvature matrix one step prior to the OMD update ($A_t = \gamma H_t + (1-\gamma)\lambda I_d$) ensures historical Hessians carry the exact weight $\gamma^{t-s}$, which is critical for canceling movement terms in the discounted inverse-regret proof.
- **Fixed-time conditional Jensen trick bypasses non-supermartingale discounting**: When exponential discounting breaks Ville's inequality, exploiting the concavity of $x \mapsto x^{\gamma^{t-1-s}}$ delivers a clean fixed-time exponential moment bound that upgrades to uniform-in-$t$ concentration via a $\pi^2 t^2/6$ union bound—a reusable template for other discounted online learning analyses.
- **Rigorous clipped discount-factor analysis**: Unlike prior works that implicitly restrict to sublinear $P_T$ or $\Gamma_T$ so that unconstrained $\gamma$ tuning remains valid, clipping $\gamma \in [1/T, 1)$ yields a self-consistent three-regime guarantee across all drift magnitudes.

## Limitations & Future Work
- **Optimal $\gamma$ requires prior knowledge of $P_T$ or $\Gamma_T$**: Achieving the tuned dynamic regret rates in Theorems 6 and 7 requires knowing the path length or number of change points in advance; achieving prior-free adaptivity while keeping $\mathcal{O}(1)$ per-round cost remains open.
- **Residual $c_\mu^{-1/3}$ dependence in piecewise-stationary settings**: Compared to the $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$ bound of SCB-PW-WeightUCB, DOMD-GLB retains a $c_\mu^{-1/3}$ factor as a trade-off for constant-time online updates, which the authors note as a nontrivial open problem.
- **Limited empirical scope**: Experiments are restricted to synthetic Bernoulli logistic bandits with $d=5, T=5000, N=30$ and reported only as plots; higher dimensions, other GLM families (e.g., Poisson or binomial), and real-world recommendation or pricing benchmarks are not evaluated.
- **Exogenous drift and bounded reward assumptions**: The theory assumes the parameter path $\{\theta_t^\star\}$ is oblivious to reward noise and rewards lie in $[0, R]$ almost surely, leaving adaptive adversarial drift and unbounded sub-Gaussian or heavy-tailed noise unaddressed.

## Related Work & Insights
- **vs GLB-OMD (Zhang et al., 2025)**: GLB-OMD achieved the first one-pass $\mathcal{O}(1)$-cost OMD algorithm for stationary GLBs using undiscounted Hessians and Ville's inequality; DOMD-GLB extends this paradigm to nonstationary environments by introducing pre-update discounted geometry, fixed-time Jensen concentration, and loss-space drift bounds.
- **vs SCB-WeightUCB / SCB-PW-WeightUCB (Wang et al., 2023)**: Those discounted MLE methods attain $\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ (drifting) and $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$ (piecewise-stationary) but require $\mathcal{O}(t)$ memory and non-convex projections without polynomial-time guarantees; DOMD-GLB matches the drifting order at $\mathcal{O}(1)$ cost and outperforms both empirically.
- **vs MASTER + GLM-UCB (Wei & Luo, 2021)**: MASTER achieves optimal prior-free rates ($P_T^{1/3}T^{2/3}$ and $\sqrt{\Gamma_T T}$) for fixed action sets at $\mathcal{O}(t\log t)$ memory, whereas DOMD-GLB handles time-varying contextual action sets $\mathcal{X}_t$ with constant per-round cost and much stronger empirical performance.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First successful extension of online mirror descent to nonstationary GLBs with clean solutions to discounted geometry and non-supermartingale concentration.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers both drifting and piecewise-stationary synthetic benchmarks against key baselines, though limited to low-dimensional logistic bandits without real datasets or raw result tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, transparent proof sketch, rigorous clipped-tuning treatment, and honest comparison of assumptions against prior work.
- Value: ⭐⭐⭐⭐☆ Establishes the first constant-time, constant-memory theoretical foundation for nonstationary GLBs, paving the way for practical and prior-free online nonstationary bandit algorithms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)
- [\[ICLR 2026\] Single Index Bandits: Generalized Linear Contextual Bandits with Unknown Reward Functions](../../ICLR2026/reinforcement_learning/single_index_bandits_generalized_linear_contextual_bandits_with_unknown_reward_f.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[NeurIPS 2025\] Generalized Linear Bandits: Almost Optimal Regret with One-Pass Update](../../NeurIPS2025/reinforcement_learning/generalized_linear_bandits_almost_optimal_regret_with_one-pass_update.md)

</div>

<!-- RELATED:END -->
