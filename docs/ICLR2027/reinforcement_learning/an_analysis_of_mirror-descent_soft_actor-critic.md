---
title: >-
  [Paper Note] An analysis of Mirror-Descent Soft Actor-Critic
description: >-
  [ICLR 2027][Reinforcement Learning][Soft Actor-Critic] Proves an O(N^{-1/5}) finite-time convergence rate for population-level squashed-Gaussian SAC with single-step projected gradient updates under a policy mirror descent target and a Legendre-operator critic curvature condition.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Soft Actor-Critic
  - Policy Mirror Descent
  - Entropy Regularization
date: 2026-12-19
content_hash: 277903f53d961b07
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/) for clean math rendering, diagrams, and cross-venue search.

# An analysis of Mirror-Descent Soft Actor-Critic

**Conference**: ICLR 2027  
**arXiv**: [2609.35466](https://arxiv.org/abs/2609.35466)  
**OpenReview**: [https://openreview.net/forum?id=QIsLeS9PxV](https://openreview.net/forum?id=QIsLeS9PxV)  
**Area**: Reinforcement Learning  
**Keywords**: Soft Actor-Critic, Policy Mirror Descent, Entropy Regularization, Squashed Gaussian Policy, Convergence Analysis  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/](https://en.papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/)  

## TL;DR
This paper establishes the first finite-time convergence guarantee for a population-level formalization of Soft Actor-Critic (SAC) with squashed Gaussian policies and single-step projected gradient actor updates, proving an $\mathcal{O}(N^{-1/5})$ best-iterate rate under a policy mirror descent target and a Legendre-operator critic curvature condition while showing that the mirror-descent step size $\lambda$ eliminates the non-vanishing tracking floor suffered by the classical Gibbs target.

## Background & Motivation
Soft Actor-Critic (SAC) is a cornerstone off-policy algorithm for entropy-regularized reinforcement learning in continuous action spaces. Practical implementations parametrize the actor as a squashed Gaussian—applying a component-wise $\tanh$ map to a Gaussian to enforce bounded actions—and minimize the reverse Kullback–Leibler (KL) divergence toward a critic-induced target policy. Rather than solving this projection exactly, SAC takes only one or a few gradient descent steps toward a moving target at each iteration.

A wide gap separates this practical recipe from existing theory. Policy mirror descent (PMD) analyses establish exponential convergence in abstract policy spaces under exact projections, leaving parametrized squashed Gaussians and single-step inexact updates uncovered. Meanwhile, the reverse-KL actor objective is generally non-convex, and the $\tanh$ squashing causes policy log-densities to diverge near the boundary of $(-1,1)^M$, breaking standard regularity hypotheses and classical performance difference lemmas. Compounding the difficulty, the classical Gibbs target can jump abruptly as critic estimates change, making it hard for a single-step actor to track.

This paper tackles the population-level SAC problem by replacing the classical Gibbs target with a policy mirror descent target equipped with a proximal KL penalty and analyzing the geometry and tracking dynamics of single-step projected gradient updates. **Core idea: exploit the invariance of reverse KL under push-forward bijections to express the actor Hessian through a generalized Legendre differential operator on the critic, deriving sufficient conditions for strong convexity and smoothness while using the mirror-descent step size $\lambda$ to trade off policy improvement against actor tracking error and achieve an $\mathcal{O}(N^{-1/5})$ finite-time rate.**

## Method

### Overall Architecture
The analysis is set in an infinite-horizon discounted entropy-regularized MDP $(S, A, P, c, \gamma)$ over an arbitrary Polish state space $S$, bounded continuous action space $A = (-1,1)^M$, and temperature $\tau > 0$. The actor class $\Pi_\Sigma$ consists of squashed Gaussian policies formed by pushing forward fixed-covariance Gaussians $q_w(\cdot|s) = \mathcal{N}(x(s)^\top w, \Sigma)$ through $\tanh$, with linear mean parameters constrained to the Euclidean ball $\mathfrak{B}(\mathrm{R})$.

At each iteration $n$, the algorithm receives a critic estimate $\widehat{Q}^n$ from an $\varepsilon_{\mathrm{crit}}$-accurate oracle, updates an exponentially weighted replay state distribution $\rho_{n+1} = (1-\chi\lambda)\rho_n + \chi\lambda d_\rho^{\pi_{w^n}}$, forms the next mirror-descent target policy $\pi^{n+1}$ recursively from $\pi^n$, and performs a single projected gradient descent step on the reverse-KL loss $J_{n+1}(w, \pi^{n+1})$. The theoretical pipeline links four components: a bounded-entropy performance difference decomposition for unbounded log-density policies, a Legendre-operator curvature condition ensuring strong convexity and smoothness, explicit tracking-error bounds contrasting PMD and Gibbs targets, and a step-size trade-off yielding global finite-time convergence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Actor parameter w^n<br/>& critic oracle Q̂^n"] --> B["Mirror-descent target & replay<br/>recursive π^{n+1} and ρ_{n+1}"]
    B --> C["Single-step projected gradient<br/>reverse-KL loss J_{n+1}(w, π^{n+1})"]
    C --> D["Legendre curvature condition<br/>strong convexity & smoothness"]
    D --> E["Tracking error & rate trade-off<br/>λ ∝ N^{-4/5} yields O(N^{-1/5})"]
```

### Key Designs

**1. Push-forward squashed Gaussian formalization and bounded-entropy analysis: overcoming unbounded boundary log-densities**

Because the Jacobian determinant of $\tanh$ vanishes at the boundary of $(-1,1)^M$, the log-density $\log(d\pi_w/d\Lambda)$ of a squashed Gaussian policy is unbounded, invalidating standard entropy-regularized performance difference arguments. Modeling the policy class rigorously as push-forward measures $\pi_w = (\tanh)_\# q_w$, the authors show that whenever $w \in \mathfrak{B}(\mathrm{R})$ and the feature map has bounded operator norm, the differential entropy $\mathrm{H}(\pi_w(\cdot|s))$ remains uniformly lower-bounded by $-K_{\Sigma,\mathrm{R}}$ across all states.

Armed with bounded entropy, the paper proves a generalized performance difference lemma and establishes that the entropy gap between the actor and the target policy is controlled by the square root of their reverse KL divergence, $|\mathrm{H}(\pi_{w^n}) - \mathrm{H}(\pi^n)| \le C_{\mathrm{KL}}\sqrt{\mathrm{KL}(\pi_{w^n}|\pi^n)}$. Theorem 1 then decomposes the best-iterate value suboptimality into an underlying mirror-descent progress term $\mathcal{O}(\frac{1}{\lambda n} + \lambda)$, an averaged square-root actor tracking error, and an irreducible approximation error $\varepsilon_{\mathrm{approx}}(n)$ combining critic error $\varepsilon_{\mathrm{crit}}$ and Gaussian projection error $\varepsilon_{\mathrm{act}}^k$.

**2. Policy mirror descent target and exponential replay dynamics: coupling target and data drift through $\lambda$**

Whereas standard SAC projects onto the instantaneous Gibbs measure $\pi_{\mathrm{G}}^{n+1} \propto \exp(-\widehat{Q}^n/\tau)$, the mirror-descent target $\pi^{n+1}$ penalizes deviation from the previous target $\pi^n$ via $\frac{1}{\lambda}\mathrm{KL}(m|\pi^n)$. Unrolling from a uniform initial policy $\pi^0 = \Lambda$ reveals that $\pi^{n+1}$ is a Boltzmann distribution over an exponentially weighted average of all past critic estimates with decay factor $1 - \tau\lambda$; setting $\lambda = 1/\tau$ recovers the classical Gibbs target exactly.

To reflect off-policy replay buffers, the state law $\rho_n$ is modeled as an exponential moving mixture of past discounted state-occupancy measures $d_\rho^{\pi_{w^j}}$ with mixing weight $\chi\lambda$. This construction guarantees $\rho_n \ge (1-\gamma)\rho$ at every step—preserving the minimum eigenvalue lower bound of the feature covariance—while ensuring that consecutive replay distributions shift by at most $\mathcal{O}(\chi\lambda)$.

**3. Legendre differential operator curvature condition: securing strong convexity and smoothness of reverse KL**

Even with linear mean parametrization, the reverse-KL objective $w \mapsto J_n(w, \pi^n)$ is generally non-convex due to $\tanh$ squashing and arbitrary critic curvature. Using the invariance of KL divergence under measurable bijections (Dupuis–Ellis lemma), the authors pull the loss back to the unconstrained Gaussian space $\mathbb{R}^M$. Differentiating twice splits the Hessian with respect to the Gaussian variable $u$ into a positive-definite entropy contribution $2D(a)$ and an adversarial critic curvature term governed by the operator $\mathcal{T}$:

$$
(\mathcal{T}f)(a) := D(a)^{\frac{1}{2}}\nabla_a^2 f(a) D(a)^{\frac{1}{2}} - 2\operatorname{diag}\bigl(a_1\partial_{a_1}f(a), \ldots, a_M\partial_{a_M}f(a)\bigr)
$$

where $D(a) = \operatorname{diag}(1-a_1^2, \ldots, 1-a_M^2)$. When $M=1$, $\mathcal{T}f$ reduces to the classical Legendre differential operator $\frac{d}{da}((1-a^2)f'(a))$. Theorem 2 proves that whenever the worst-case critic curvature $R_{\widehat{Q}} := \sup_{n,s,a}|\mathcal{T}(\widehat{Q}^n(s,\cdot))(a)|_{\mathrm{op}}$ satisfies $R_{\widehat{Q}}/2 < \tau$, the entropy curvature dominates adverse critic curvature, rendering both the PMD and Gibbs actor objectives uniformly strongly convex and $(2 + R_{\widehat{Q}}/\tau)$-smooth on $\mathfrak{B}(\mathrm{R})$ for any radius $\mathrm{R} > 0$.

**4. Actor tracking separation and the $\mathcal{O}(N^{-1/5})$ convergence trade-off: why PMD beats Gibbs under single-step updates**

Under strong convexity and smoothness, a single projected gradient step contracts toward the current minimizer $w_*^n$, but target and replay updates shift the minimizer by $|w_*^{n+1} - w_*^n|_2^2$ at each step. Lemma 2 proves that for the PMD target, both log-density drift and replay drift scale with $\lambda$, yielding an averaged tracking error of $\mathcal{O}\bigl((\frac{1}{hn} + \frac{\lambda}{h^2})^{1/4}\bigr)$. By contrast, Corollary 1 shows that the classical Gibbs target suffers a tracking bound of $\mathcal{O}\bigl((\frac{1}{hn} + \frac{1}{h^2}(\frac{1}{\tau} + \chi\lambda))^{1/4}\bigr)$, which contains a non-vanishing floor $1/\tau$ even when replay updates are arbitrarily slow.

This exposes a sharp optimization trade-off for Mirror-Descent SAC: smaller $\lambda$ slows target drift and sharpens actor tracking, whereas larger $\lambda$ accelerates the underlying mirror-descent progress term $1/(\lambda N)$. Choosing $\lambda = \frac{\vartheta}{2} N^{-4/5}$ with $\vartheta = \min\{1/\tau, 1/\chi\}$ and step size $0 < h < \frac{\tau}{2\tau + R_{\widehat{Q}}}$ balances these two effects in Theorem 3, establishing the global best-iterate bound:

$$
\min_{0 \le r \le N-1} V_\tau^{\pi_{w^r}}(\rho) - V_\tau^{\pi^*}(\rho) \le C\left(N^{-\frac{1}{5}} + \varepsilon_{\mathrm{approx}}(N)\right)
$$

### Loss & Training
Algorithm 1 updates the actor via one projected gradient step $w^{n+1} = \mathcal{P}_{\mathfrak{B}(\mathrm{R})}(w^n - h\nabla_w J_{n+1}(w^n, \pi^{n+1}))$ on the population reverse-KL objective $J_{n+1}(w, \pi^{n+1}) = \int_S \mathrm{KL}(\pi_w(\cdot|s) | \pi^{n+1}(\cdot|s))\rho_{n+1}(ds)$. The guarantees rest on three assumptions: (1) a $C^2$-in-action, uniformly bounded critic oracle with uniform accuracy $|\widehat{Q}^n - Q_\tau^{\pi_{w^n}}|_{B_b(S\times A)} \le \varepsilon_{\mathrm{crit}}$; (2) optimal-occupancy $L^2(\rho)$ concentrability $|dd_\rho^{\pi^*}/d\rho|_{L^2(\rho)} \le A_2$ (strictly weaker than uniform $L^\infty$ or all-policy concentrability); and (3) a non-degenerate initial feature covariance with minimum eigenvalue $\lambda_P > 0$.

## Key Experimental Results
As a theory-focused paper, the empirical validation is carried out on a synthetic continuous-action MDP (Appendix J) with quadratic costs, action-affine transitions, tabular states with canonical basis features, and exact linear critic solves ($A=(-1,1)^M$, $\tau=1, \gamma=0.9, h=0.01, \chi=1, \Sigma=0.15^2 I_M, \mathrm{R}=\sqrt{|S|M}$). Results are reported as curve plots (Figures 1 and 2) rather than numerical tables.

### Main Results
The table below summarizes the paper's core theoretical comparison between Mirror-Descent SAC and classical Gibbs-target SAC (Theorems 2–3, Lemma 2, and Corollary 1):

| Comparison Axis | Mirror-Descent SAC (Primary Focus) | Classical Gibbs-Target SAC | Key Takeaway |
|---|---|---|---|
| Target policy | Recursive PMD target $\pi^{n+1} \propto (\pi^n)^{1-\tau\lambda}\exp(-\lambda\widehat{Q}^n)$ | Instantaneous Gibbs target $\pi_{\mathrm{G}}^{n+1} \propto \exp(-\widehat{Q}^n/\tau)$ | Coincides when $\lambda = 1/\tau$ |
| Strong convexity & smoothness | $R_{\widehat{Q}}/2 < \tau$ | $R_{\widehat{Q}}/2 < \tau$ | Shared Legendre-operator curvature threshold |
| One-step minimizer drift $\|w_*^{n+1}-w_*^n\|_2^2$ | $\mathcal{O}(\lambda)$ | $\mathcal{O}(1/\tau + \chi\lambda)$ | Gibbs target incurs a $\lambda$-independent $1/\tau$ jump |
| Averaged actor tracking error $e_n$ | $\mathcal{O}\bigl((\frac{1}{hn} + \frac{\lambda}{h^2})^{1/4}\bigr)$ | $\mathcal{O}\bigl((\frac{1}{hn} + \frac{1}{h^2}(\frac{1}{\tau} + \chi\lambda))^{1/4}\bigr)$ | PMD drives tracking error down via $\lambda$; Gibbs retains a floor |
| Finite-time convergence rate | $\mathcal{O}(N^{-1/5}) + \mathcal{O}(\varepsilon_{\mathrm{approx}}(N))$ ($\lambda \propto N^{-4/5}$) | No vanishing-tracking-error rate established | PMD balances progress and tracking through $\lambda$ |

### Ablation Study
Two controlled numerical studies in Appendix J isolate the roles of the Legendre curvature condition (Figure 1) and the proximal step size $\lambda$ (Figure 2):

| Experimental Setup (Appendix J MDP) | Controlled Variables | Observed Behavior & Theoretical Alignment |
|---|---|---|
| Figure 1: Curvature condition (green vs. orange) | Matched critic error $\varepsilon_{\mathrm{crit}}$ with cosine perturbations of frequency $r=(0.6,0.8,1,1.2)$ ($R_{\widehat{Q}}/2 < \tau$) vs. $r=(6,7,8,9)$ ($R_{\widehat{Q}}/2 > \tau$), across multiple $\|S\|$ and $M$ values (9 paired seeds) | Equal $\varepsilon_{\mathrm{crit}}$ produces sharply different dynamics depending on curvature; satisfying Theorem 2 yields stable convergence, while violating it degrades training |
| Figure 2: Tracking error vs. $\lambda$ (solid vs. dashed) | Exact critics ($\varepsilon_{\mathrm{crit}}=0$), sweeping $\lambda$ across 4 actor budgets $n$ for PMD target (solid) vs. Gibbs target (dashed, where $\lambda$ only affects replay law $\rho_n$) | PMD tracking error $e_n$ decreases steadily as $\lambda$ shrinks (confirming Lemma 2), whereas the Gibbs target stalls at a non-zero tracking plateau even at small $\lambda$ and large $n$ (confirming Corollary 1) |

### Key Findings
- **Critic curvature matters independently of critic error magnitude**: Figure 1 demonstrates that two critics with identical supremum error $\varepsilon_{\mathrm{crit}}$ behave very differently when high-frequency oscillations push $R_{\widehat{Q}}/2$ above $\tau$, directly validating the geometric threshold in Theorem 2.
- **The proximal parameter $\lambda$ is an explicit knob for single-step actor tracking**: Figure 2 confirms that slowing target evolution through PMD allows a single-step gradient actor to track accurately as $\lambda \to 0$, whereas the Gibbs target leaves an unavoidable $1/\tau$ error floor.
- **Explicit admissibility for smooth Fourier critics**: Remark 1 in Appendix D translates the Legendre condition into a concrete frequency bound $(\sum_j (|\omega_j|_2^2 + 2|\omega_j|_2)^2)^{1/2} < 2\tau/\mathrm{C}$, showing that higher entropy temperature $\tau$ or smoother critics enlarge the strongly convex regime.

## Highlights & Insights
- **Emergence of the Legendre differential operator**: Pulling the squashed-Gaussian reverse-KL loss back to $\mathbb{R}^M$ collapses the second-order $\tanh$ chain rule into the generalized Legendre operator $\mathcal{T}$. This yields a clean, checkable threshold $R_{\widehat{Q}}/2 < \tau$ that makes the stabilizing role of entropy regularization geometrically transparent.
- **Faithful modeling of practical SAC mechanics**: Rather than assuming abstract policy-space updates or exact KL projections, the framework incorporates $\tanh$-squashed Gaussians, unbounded boundary log-densities, single-step projected gradients, and exponentially mixed replay laws in a single unified analysis.
- **Principled justification for proximal target smoothing**: Demonstrating that Gibbs targets impose a non-vanishing $1/\tau$ tracking floor while PMD targets reduce drift to $\mathcal{O}(\lambda)$ provides a reusable proof template for other off-policy methods that track moving Boltzmann or energy-based targets with inexact actor updates.

## Limitations & Future Work
- **Population-level analysis without sampling noise**: As acknowledged by the authors, all expectations and gradients are exact; finite-sample stochastic gradient noise, Markovian sampling bias, and finite replay buffer effects remain open.
- **Critic oracle abstraction**: The critic is treated as an exogenous $\varepsilon_{\mathrm{crit}}$-accurate oracle whose curvature stays bounded by $R_{\widehat{Q}}/2 < \tau$ at every iteration, leaving coupled actor-critic TD dynamics and deep critic smoothness control for future work.
- **Restricted actor class and conservative rate**: The actor uses a fixed diagonal covariance $\Sigma$ and linear mean parametrization rather than learned state-dependent variance or neural networks. Moreover, the $\mathcal{O}(N^{-1/5})$ best-iterate rate could potentially be tightened by analyzing interior minimizers (large enough $\mathrm{R}$) or jointly tracking critic convergence.

## Related Work & Insights
- **vs Haarnoja et al. (2018a/b, SAC)**: Original SAC projects onto a Gibbs target and establishes soft policy iteration convergence in tabular settings with exact projections; this paper extends theoretical guarantees to continuous bounded actions, squashed Gaussians, and single-step updates, exposing the Gibbs tracking floor.
- **vs Tomar et al. (2021, MDPO) & Lan (2023, PMD)**: MDPO demonstrated the empirical appeal of mirror-descent targets in SAC, while Lan (2023) and Zorba et al. (2026) proved exponential policy-space convergence for PMD; this work bridges policy-space PMD to parametrized single-step gradient SAC.
- **vs Barakat et al. (2022) & Olshevsky & Gharesifard (2023, single-timescale AC)**: Prior single-timescale actor-critic tracking analyses typically target unregularized or standard policy-gradient formulations; this paper addresses the specific non-convexity of reverse-KL projection and boundary singularities of $\tanh$-squashed policies.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First finite-time convergence guarantee for squashed-Gaussian SAC with single-step updates, with an insightful Legendre-operator characterization of strong convexity.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Clean synthetic MDP experiments verify the two main theoretical mechanisms, though numerical summary tables and standard continuous-control benchmarks are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous measure-theoretic setup, well-structured proofs, and clear exposition of the central tracking-versus-progress trade-off.
- Value: ⭐⭐⭐⭐☆ Establishes a solid theoretical foundation for understanding entropy temperature, critic smoothness, and proximal targets in practical SAC, pointing naturally toward sample-complexity and coupled-critic extensions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)
- [\[ICLR 2026\] Chunking the Critic: A Transformer-based Soft Actor-Critic with N-Step Returns](../../ICLR2026/reinforcement_learning/chunking_the_critic_a_transformer-based_soft_actor-critic_with_n-step_returns.md)
- [\[ICLR 2026\] DR-SAC: Distributionally Robust Soft Actor-Critic for Reinforcement Learning under Uncertainty](../../ICLR2026/reinforcement_learning/dr-sac_distributionally_robust_soft_actor-critic_for_reinforcement_learning_unde.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)

</div>

<!-- RELATED:END -->
