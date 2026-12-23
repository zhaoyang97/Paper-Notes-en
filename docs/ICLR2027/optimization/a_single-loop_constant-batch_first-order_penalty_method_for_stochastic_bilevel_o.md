---
title: >-
  [Paper Note] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization
description: >-
  [ICLR 2027][Optimization & Theory][Stochastic Bilevel Optimization] SICO combines per-iteration projected lower-level coupling with an exponential moving average upper-level gradient estimator to achieve O(kappa^11 eps^-6) and O(kappa^9 eps^-4) first-order sample complexity in a single loop with O(1) batch size.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Stochastic Bilevel Optimization
  - First-Order Penalty Method
  - Single-Loop Algorithm
date: 2026-12-19
content_hash: 0132e339ba7e65e4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/) for clean math rendering, diagrams, and cross-venue search.

# A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization

**Conference**: ICLR 2027  
**arXiv**: [2610.07290](https://arxiv.org/abs/2610.07290)  
**OpenReview**: [https://openreview.net/forum?id=Z8CJon2kYe](https://openreview.net/forum?id=Z8CJon2kYe)  
**Area**: Optimization & Theory  
**Keywords**: Stochastic Bilevel Optimization, First-Order Penalty Method, Single-Loop Algorithm, Constant Batch Size, Convergence Analysis  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/](https://en.papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/)  

## TL;DR
This paper introduces SICO, a single-loop, constant-batch fully first-order penalty method for nonconvex-strongly convex stochastic bilevel optimization that pairs per-iteration projected lower-level coupling with an exponential moving average upper-level gradient estimator, achieving $O(\kappa^{11}\epsilon^{-6})$ sample complexity under bounded variance and $O(\kappa^9\epsilon^{-4})$ under lower-level mean-square smoothness.

## Background & Motivation
Nonconvex-strongly convex (NC-SC) stochastic bilevel optimization (SBO) underpins hyperparameter optimization, data hyper-cleaning, and meta-learning. Classical approaches differentiate through the lower-level solution map via implicit differentiation, requiring inverse Hessians or Hessian/Jacobian-vector products that become prohibitive at scale. To eliminate second-order oracles altogether, recent work has turned to fully first-order value-function penalty reformulations (such as F2SA, F3SA, F2BSA, F3BSA, and Stoc-SGHA) that rely solely on standard stochastic gradients of the upper- and lower-level objectives.

Yet existing fully first-order algorithms face a sharp trade-off between algorithmic simplicity and optimal sample complexity. Driving the penalty approximation error down to $O(\epsilon)$ requires a large penalty parameter $\lambda = \Theta(\epsilon^{-1})$, which amplifies both lower-level tracking errors and stochastic gradient variance by $O(\lambda^2)$. Consequently, methods achieving the best-known $O(\epsilon^{-6})$ rate under bounded variance or $O(\epsilon^{-4})$ under mean-square smoothness (MSS) rely on nested inner loops (Kwon et al., 2024; F2BSA/F3BSA), $\epsilon$-dependent large batches of size $O(\epsilon^{-4})$ or $O(\epsilon^{-2})$ (Kwon et al., 2024; Stoc-SGHA), or both. Meanwhile, single-loop constant-batch methods such as F2SA and Yang (2026) stall at $O(\epsilon^{-7})$, and F3SA achieves only $O(\epsilon^{-5})$ under MSS. Whether a single-loop, constant-batch fully first-order method can match the best-known complexity has been highlighted as an open problem in the literature.

This paper shows that neither nested loops nor large batches are necessary once relative lower-level tracking error and upper-level gradient variance are controlled jointly; moreover, the authors reveal via an explicit counterexample that a key contraction inequality used in prior projected-coupling analysis (Kwon et al., 2024) does not hold in general. **Core idea: propose SICO, which takes one stochastic-gradient step for both the penalized and original lower-level problems at each iteration, projects their iterates onto an $O(\lambda^{-1})$-radius ball to bound their separation, stabilizes the upper-level gradient estimate via an exponential moving average (EMA), and establishes a corrected strongly monotone contraction bound for the iterate gap.**

## Method

### Overall Architecture
For a smooth nonconvex upper-level objective $f(\mathbf{w}, \mathbf{y})$ and a jointly smooth, strongly convex lower-level objective $g(\mathbf{w}, \mathbf{y})$, SICO optimizes the value-function penalty surrogate $\mathcal{L}_\lambda^*(\mathbf{w}) = \min_{\mathbf{y}} \{f(\mathbf{w},\mathbf{y}) + \lambda[g(\mathbf{w},\mathbf{y}) - \min_{\mathbf{z}} g(\mathbf{w},\mathbf{z})]\}$, whose gradient requires only first-order derivatives: $\nabla \mathcal{L}_\lambda^*(\mathbf{w}) = \nabla_1 f(\mathbf{w},\mathbf{y}_\lambda^*(\mathbf{w})) + \lambda[\nabla_1 g(\mathbf{w},\mathbf{y}_\lambda^*(\mathbf{w})) - \nabla_1 g(\mathbf{w},\mathbf{y}^*(\mathbf{w}))]$. The algorithm maintains only the upper-level variable $\mathbf{w}_t$, two lower-level trackers $\mathbf{y}_t$ (for $\mathbf{y}_\lambda^*(\mathbf{w}_t)$) and $\mathbf{z}_t$ (for $\mathbf{y}^*(\mathbf{w}_t)$), and an upper-level momentum vector $\mathbf{v}_t$. Each iteration draws four independent $O(1)$ mini-batches, performs one coupled projected SGD update on $(\mathbf{y}_t, \mathbf{z}_t)$, forms the first-order difference hypergradient estimate, and updates $\mathbf{w}_t$ through EMA in a single loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Iterates<br/>w_t, y_t, z_t, v_t"] --> B["Sample Constant-Size Batches<br/>B_fy, B_gy, B_fw, B_gw"]
    B --> C["Projected Lower-Level Tracking<br/>1 SGD step each for y, z + ball projection"]
    C --> D["EMA Upper-Level Gradient Estimation<br/>First-order difference estimator + EMA"]
    D --> E["Update Upper-Level Variable w_{t+1}<br/>Proceed to next iteration"]
    E -->|t < T| A
    E -->|t = T| F["Output Uniformly Sampled w_tau"]
```

### Key Designs

**1. Projected Lower-Level Tracking: preventing $O(\lambda^2)$ bias blow-up without inner loops**

When $\lambda = \Theta(\epsilon^{-1})$, updating $\mathbf{y}_t$ and $\mathbf{z}_t$ independently via single-step SGD causes the squared bias of the upper-level gradient estimator to scale as $O(\lambda^2)(\|\mathbf{y}_{t+1}-\mathbf{y}_\lambda^*(\mathbf{w}_t)\|^2 + \|\mathbf{z}_{t+1}-\mathbf{y}^*(\mathbf{w}_t)\|^2)$, degrading sample complexity to $O(\epsilon^{-7})$. However, $\mu_g$-strong convexity of $g$ and $C_f$-Lipschitz continuity of $f$ in $\mathbf{y}$ guarantee that the two exact lower-level minimizers always lie within $r_\lambda := C_f / (\mu_g \lambda)$ of each other.

At every iteration, SICO applies one SGD step of size $\gamma$ to both $\mathbf{y}_t$ and $\mathbf{z}_t$ using a shared lower-level batch $\mathcal{B}_{gy}^t$, and immediately projects the provisional iterate $\bar{\mathbf{z}}_t$ onto the closed Euclidean ball of radius $r_\lambda$ centered at $\mathbf{y}_{t+1}$:

$$\mathbf{y}_{t+1} = \mathbf{y}_t - \gamma \hat{G}_t^y, \qquad \bar{\mathbf{z}}_t = \mathbf{z}_t - \gamma \hat{G}_t^z, \qquad \mathbf{z}_{t+1} = \Pi_{\mathbb{B}(\mathbf{y}_{t+1}, r_\lambda)}(\bar{\mathbf{z}}_t)$$

This projection constrains only the relative separation $\mathbf{s}_t := \mathbf{y}_t - \mathbf{z}_t$ rather than the individual locations of $\mathbf{y}_t$ and $\mathbf{z}_t$. As a result, the upper-level squared bias decomposes into an $O(1)$-weighted absolute tracking error on $\mathbf{y}$ plus an $O(\lambda^2)$-weighted relative gap error on $\mathbf{s}$. Under lower-level mean-square smoothness, pairing the shared batch $\mathcal{B}_{gw}^t$ with $\|\mathbf{y}_{t+1}-\mathbf{z}_{t+1}\| \le r_\lambda$ further cancels $\lambda$ from the variance of $\lambda(\nabla_1 g(\mathbf{w}_t,\mathbf{y}_{t+1}) - \nabla_1 g(\mathbf{w}_t,\mathbf{z}_{t+1}))$ completely.

**2. EMA Upper-Level Gradient Estimation: replacing $\epsilon$-dependent large batches with $O(1)$ sampling**

Given the coupled lower-level iterates $(\mathbf{y}_{t+1}, \mathbf{z}_{t+1})$, SICO constructs the first-order stochastic estimator $\hat{G}_t^w = \nabla_1 f(\mathbf{w}_t, \mathbf{y}_{t+1}, \mathcal{B}_{fw}^t) + \lambda[\nabla_1 g(\mathbf{w}_t, \mathbf{y}_{t+1}, \mathcal{B}_{gw}^t) - \nabla_1 g(\mathbf{w}_t, \mathbf{z}_{t+1}, \mathcal{B}_{gw}^t)]$. Under standard bounded variance with a constant batch size $B = O(1)$, its variance scales as $O(\lambda^2 / B)$, which forced prior methods (Kwon et al., 2024; Stoc-SGHA) to inflate batch sizes to $O(\epsilon^{-4})$ or $O(\epsilon^{-2})$.

SICO instead smooths $\hat{G}_t^w$ with a standard exponential moving average $\mathbf{v}_{t+1} = (1-\beta)\mathbf{v}_t + \beta \hat{G}_t^w$ and updates $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \mathbf{v}_{t+1}$. In the recursion for the gradient estimation error $V_t = \|\mathbf{v}_{t+1} - \nabla \mathcal{L}_\lambda^*(\mathbf{w}_t)\|^2$, the stochastic variance is attenuated by $\beta^2$ while the squared bias is weighted by $\beta$. Combined with the $\lambda$-independent smoothness constant $L_* = O(\bar{\ell}\kappa^3)$ of $\mathcal{L}_\lambda^*(\mathbf{w})$ (Chen et al., 2025), choosing a small $\beta$ suppresses the $O(\lambda^2)$ noise using only $O(1)$ samples per step without forcing an overly small outer step size from smoothness alone.

**3. Corrected Strongly Monotone Gap Contraction Analysis: fixing the coupled tracking proof**

Extending projected coupling to a single-loop analysis requires a valid one-step contraction recursion for the relative tracking error $S_t := \|\mathbf{s}_{t+1} - \mathbf{s}^*(\mathbf{w}_t)\|^2$. Prior analysis (Kwon et al., 2024) relied on an inequality of the form $\langle G_t^s, \mathbf{s}_t - \mathbf{s}_t^* \rangle \ge c \|\mathbf{s}_t - \mathbf{s}_t^*\|^2$ (where $G_t^s = \mathbf{E}_t[\hat{G}_t^y - \hat{G}_t^z]$). Appendix D provides a clean 1D counterexample ($f(w,y) = \cos y - 1$, $g(w,y) = \frac{1}{2}y^2$) showing that this inequality fails even with exact gradients.

To establish a rigorous bound, the authors introduce the auxiliary mapping $H(\mathbf{w}, \mathbf{y}, \mathbf{s}) := \lambda^{-1}\nabla_2 f(\mathbf{w}, \mathbf{y}) + \nabla_2 g(\mathbf{w}, \mathbf{y}) - \nabla_2 g(\mathbf{w}, \mathbf{y}-\mathbf{s})$, which is $\mu_g$-strongly monotone in $\mathbf{s}$ for any fixed $(\mathbf{w}, \mathbf{y})$ and vanishes at $(\mathbf{w}_t, \mathbf{y}_\lambda^*(\mathbf{w}_t), \mathbf{s}_t^*)$. Splitting the inner product at $H(\mathbf{w}_t, \mathbf{y}_t, \mathbf{s}_t^*)$ yields a corrected lower bound that explicitly accounts for the $\mathbf{y}$-tracking error:

$$\langle G_t^s, \mathbf{s}_t - \mathbf{s}_t^* \rangle \ge \frac{\mu_g}{2}\|\mathbf{s}_t - \mathbf{s}_t^*\|^2 - \frac{1}{\mu_g}\left(\frac{L_f^2}{\lambda^2} + Q_g^2 r_\lambda^2\right)\|\mathbf{y}_t - \mathbf{y}_\lambda^*(\mathbf{w}_t)\|^2$$

Crucially, because $r_\lambda = O(\lambda^{-1})$, the extra error term carries an $O(\lambda^{-2})$ coefficient that cancels the $O(\lambda^2)$ factor multiplying $S_t$ in the upper-level bias bound, allowing the coupled single-loop recursion to close cleanly.

### Loss & Training
Before the main loop, SICO runs a cheap warm-up stage on the strongly convex lower-level penalized problem at $\mathbf{w}_0$ (e.g., $T_0 = O(\kappa^3)$ SGD steps) so that $\mathbf{E}[\|\mathbf{y}_0 - \mathbf{y}_\lambda^*(\mathbf{w}_0)\|^2] \le O(1/\kappa)$, and initializes $\mathbf{z}_0 = \Pi_{\mathbb{B}(\mathbf{y}_0, r_\lambda)}(\mathbf{z}_{-1})$ and $\mathbf{v}_0 = \mathbf{0}$. With constant batch size $B = O(1)$ throughout:

- **Bounded variance only (Theorem 1)**: $\lambda = \Theta(\kappa^3/\epsilon)$, $\beta = \Theta(\epsilon^4/\kappa^6)$, $\gamma = \Theta(\epsilon^4/\kappa^7)$, $\eta = \Theta(\epsilon^4/\kappa^{11})$, reaching $\mathbf{E}\|\nabla F(\mathbf{w}_\tau)\|^2 \le \epsilon^2$ in $T = O(\kappa^{11}\epsilon^{-6})$ stochastic first-order oracle calls.
- **With lower-level MSS (Theorem 2)**: $\lambda = \Theta(\kappa^3/\epsilon)$, $\beta = \Theta(\epsilon^2/\kappa^2)$, $\gamma = \Theta(\epsilon^2/\kappa^5)$, $\eta = \Theta(\epsilon^2/\kappa^9)$, eliminating the $\lambda$-dependence in gradient variance and improving the complexity to $T = O(\kappa^9\epsilon^{-4})$.

## Key Experimental Results

### Main Results
Table 1 in the paper compares SICO against representative fully first-order SBO methods; SICO is the only method achieving single-loop execution, $O(1)$ batch size, optimal $\epsilon$-dependence, and the sharpest known $\kappa$-dependence in both regimes:

| Algorithm | MSS | Loop | Batch Size | Sample Complexity |
|-----------|-----|------|------------|-------------------|
| F2SA (Kwon et al., 2023) | No | Single | $O(1)$ | $O(\operatorname{poly}(\kappa)\epsilon^{-7})$ |
| Yang (2026) | No | Single | $O(1)$ | $O(\kappa^{15}\epsilon^{-7})$ |
| PMLLC (Kwon et al., 2024) | No | Double | $O(\epsilon^{-4})$ | $O(\operatorname{poly}(\kappa)\epsilon^{-6})$ |
| F2BSA (Chen et al., 2025) | No | Double | $O(\epsilon^{-4})$ | $\widetilde{O}(\kappa^{12}\epsilon^{-6})$ |
| F3BSA (Chen et al., 2025) | No | Double | $O(\kappa)$ | $\widetilde{O}(\kappa^{11}\epsilon^{-6})$ |
| Stoc-SGHA (Gu et al., 2026) | No | Single | $O(\epsilon^{-4})$ | $O(\kappa^{17}\epsilon^{-6})$ |
| **SICO (Theorem 1)** | **No** | **Single** | **$O(1)$** | **$O(\kappa^{11}\epsilon^{-6})$** |
| F3SA (Kwon et al., 2023) | Yes | Single | $O(1)$ | $O(\operatorname{poly}(\kappa)\epsilon^{-5})$ |
| PMLLC (Kwon et al., 2024) | Yes | Double | $O(\epsilon^{-2})$ | $O(\operatorname{poly}(\kappa)\epsilon^{-4})$ |
| Stoc-SGHA (Gu et al., 2026) | Yes | Single | $O(\epsilon^{-2})$ | $O(\kappa^{11}\epsilon^{-4})$ |
| **SICO (Theorem 2)** | **Yes** | **Single** | **$O(1)$** | **$O(\kappa^9\epsilon^{-4})$** |

Numerical experiments use logistic regression with mini-batch size $64$, a budget of $10{,}000$ inner iterations, and 3 fixed random seeds (double-loop baselines F2BSA and PMLLC run 5 inner updates per outer update). The paper reports learning curves (Figures 1–6) rather than final-value tables:

| Task | Dataset & Setup | Baselines | Metric & Observed Outcome (Reported as Curves) |
|------|-----------------|-----------|------------------------------------------------|
| Data Hyper-Cleaning | MNIST / Fashion-MNIST (50k train / 10k val / 10k test), corruption rate $p \in \{0.5, 0.9, 0.99\}$, $\mu = 0.1$ | F2SA, F3SA, PMLLC, F2BSA, Stoc-SGHA, Uniform-small-weight | Reports clean-vs-corrupted weight separation $\Delta$ instead of raw garbage weight; SICO achieves the largest weight separation and fastest convergence across corruption levels (Figures 1, 3–6) |
| Regularization Selection | LIBSVM Mushroom (5802/1161/1161 split, 112 binary features, $\mu_0 = 0.1$) | F2SA, F3SA, PMLLC, F2BSA, Stoc-SGHA | Evaluates validation cross-entropy and test accuracy; SICO reaches the lowest validation cross-entropy error with fast, stable convergence (Figure 2, left two panels) |

### Ablation Study
An ablation on the Mushroom regularization selection task compares SICO against a variant without the ball projection on $\mathbf{z}$ (Figure 2, rightmost panel; curves without scalar endpoints):

| Config | Metric | Note |
|--------|--------|------|
| SICO (full model: projected coupling + EMA) | Mushroom validation cross-entropy / convergence | Fastest convergence and lowest validation error |
| SICO w/o $\mathbf{z}$-projection | Mushroom validation cross-entropy / convergence | Removing projection noticeably slows convergence, confirming the practical value of bounding $\|\mathbf{y}_{t+1}-\mathbf{z}_{t+1}\| \le r_\lambda$ |
| Uniform-small-weight baseline (hyper-cleaning) | Weight separation $\Delta$ & test accuracy | Shrinking all sample weights uniformly lowers mean garbage weight but fails to distinguish clean from corrupted samples, degrading performance |

### Key Findings
- **Projected coupling and EMA are complementary**: removing the $\mathbf{z}$-projection noticeably degrades convergence on Mushroom (Figure 2, right), while EMA enables $O(1)$ mini-batch ($B=64$) stability that outperforms double-loop and finite-difference baselines under the same inner-iteration budget.
- **Metric fix for data hyper-cleaning**: the authors show that reporting only mean garbage weight can be gamed by assigning uniformly small weights to all examples, and instead evaluate weight separation $\Delta = |G_+|^{-1}\sum_{i\in G_+}\sigma(\mathbf{w}_i) - |G_-|^{-1}\sum_{i\in G_-}\sigma(\mathbf{w}_i)$.
- **Standard assumptions without extra boundedness**: unlike concurrent single-loop Stoc-SGHA, SICO avoids finite-difference HVP approximations and does not require an almost-sure bounded-iterate assumption.

## Highlights & Insights
- **Minimal algorithmic design solving an open problem**: moving Kwon et al.'s (2024) ball projection into every iteration and pairing it with standard EMA eliminates both nested loops and $\epsilon$-dependent large batches, resolving the open question posed by Wright (2025) and Yang (2026).
- **Spotting and repairing a subtle proof gap**: instead of reusing Kwon et al.'s (2024) gap-contraction inequality, the authors construct a concise 1D counterexample ($\cos y - 1$ and $\frac{1}{2}y^2$) and derive a valid bound via the strongly monotone mapping $H(\mathbf{w}, \mathbf{y}, \mathbf{s})$ with an $O(\lambda^{-2})$ compensation term.
- **Transferable relative-projection principle**: whenever a nested or compositional optimization problem tracks two subproblem solutions known to stay within $O(\lambda^{-1})$ of each other, relative ball projection paired with shared mini-batches can keep difference-based gradient estimators well-behaved without inflating batch sizes.

## Limitations & Future Work
- **Hyperparameter dependence on unknown problem constants and $\epsilon$**: the theoretical projection radius $r_\lambda = C_f/(\mu_g \lambda)$ and step sizes $(\eta, \gamma, \beta)$ depend on $C_f, \mu_g, \kappa$ and target accuracy $\epsilon$, requiring grid search in practice.
- **High polynomial dependence on condition number and modest empirical scale**: while $O(\kappa^{11}\epsilon^{-6})$ and $O(\kappa^9\epsilon^{-4})$ are the best known among fully first-order methods, high powers of $\kappa$ can still be large on ill-conditioned problems; empirically, experiments are limited to logistic regression (MNIST, Fashion-MNIST, Mushroom) rather than deep neural networks.
- **Future directions**: developing adaptive schemes for $r_\lambda$ and time-varying $\lambda_t$, and extending the single-loop constant-batch framework to lower-level PL (non-strongly convex) or constrained bilevel problems.

## Related Work & Insights
- **vs F2SA / F3SA (Kwon et al., 2023)**: both are single-loop $O(1)$-batch first-order penalty methods, but without projected coupling they achieve only $O(\epsilon^{-7})$ and $O(\epsilon^{-5})$ (with F3SA needing MSS on both levels); SICO improves both to $O(\epsilon^{-6})$ and $O(\epsilon^{-4})$ requiring MSS only on $g$.
- **vs PMLLC (Kwon et al., 2024)**: introduced projected lower-level coupling, but relies on double loops, $O(\epsilon^{-4})$/$O(\epsilon^{-2})$ batches, and an invalid gap-contraction inequality; SICO makes it single-loop with $O(1)$ batches and fixes the core proof.
- **vs F2BSA / F3BSA (Chen et al., 2025)**: established the $\lambda$-independent smoothness of $\mathcal{L}_\lambda^*$ reused here, but still require nested inner solvers and $O(\epsilon^{-4})$ or $O(\kappa)$ batches; SICO removes inner loops and improves complexity under MSS.
- **vs Stoc-SGHA (Gu et al., 2026)**: a concurrent single-loop method using finite-difference HVP approximations that achieves $O(\kappa^{17}\epsilon^{-6})$ and $O(\kappa^{11}\epsilon^{-4})$, but requires $O(\epsilon^{-4})$/$O(\epsilon^{-2})$ batches and almost-sure bounded iterates; SICO uses $O(1)$ batches under standard assumptions with better $\kappa$-dependence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a prominent open problem in fully first-order SBO with a remarkably clean algorithm and fixes a genuine proof gap via a concrete counterexample.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers two standard bilevel benchmarks with a projection ablation and metric refinement, but stays at logistic-regression scale and presents results only as curves without summary tables.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, transparent error decomposition, and clean proof organization with an illuminating counterexample.
- Value: ⭐⭐⭐⭐⭐ Establishes the new theoretical benchmark for single-loop, constant-batch fully first-order stochastic bilevel optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] A Single-Loop First-Order Algorithm for Linearly Constrained Bilevel Optimization](../../NeurIPS2025/optimization/a_single-loop_first-order_algorithm_for_linearly_constrained_bilevel_optimizatio.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2026\] Single-Loop Byzantine-Resilient Federated Bilevel Optimization](../../ICLR2026/optimization/single-loop_byzantine-resilient_federated_bilevel_optimization.md)

</div>

<!-- RELATED:END -->
