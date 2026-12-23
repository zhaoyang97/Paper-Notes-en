---
title: >-
  [Paper Note] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences
description: >-
  [ICLR 2027][Optimization & Theory][Dynamic Regret] A black-box reduction from dynamic regret to switching regret via unbiased random comparator sequences and smooth surrogate losses, achieving minimax-optimal bounds for convex, strongly convex, and exp-concave losses.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Dynamic Regret
  - Switching Regret
  - Online Convex Optimization
date: 2026-12-19
content_hash: b5c152904abdf765
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/) for clean math rendering, diagrams, and cross-venue search.

# From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences

**Conference**: ICLR 2027  
**arXiv**: [2609.20968](https://arxiv.org/abs/2609.20968)  
**OpenReview**: [https://openreview.net/forum?id=WDdONsxZOk](https://openreview.net/forum?id=WDdONsxZOk)  
**Area**: Optimization & Theory  
**Keywords**: Dynamic Regret, Switching Regret, Online Convex Optimization, Unbiased Random Sequence, Black-Box Reduction  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/](https://en.papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/)  

## TL;DR
This paper reduces dynamic regret minimization to switching regret minimization in a black-box manner by pairing an analysis-only unbiased random comparator sequence with smooth surrogate losses on an enlarged domain, attaining minimax-optimal dynamic regret bounds (up to log factors) across general convex, strongly convex, and exp-concave losses while improving dimension dependence to dimension-free and $d^{2/3}$, respectively.

## Background & Motivation
Dynamic regret is the central performance metric in non-stationary Online Convex Optimization (OCO), measuring a learner's cumulative loss relative to an arbitrary time-varying comparator sequence $\mathbf{u}_{1:T}$ whose variation is quantified by the path length $P_T = \sum_{t=2}^T \|\mathbf{u}_t - \mathbf{u}_{t-1}\|_2$. While Zhang et al. (2018a) already established the minimax-optimal $\mathcal{O}(\sqrt{T(1+P_T)})$ bound for general convex losses via Hedge aggregation of OGD experts, exploiting curvature in strongly convex and exp-concave losses to reach the optimal $T^{1/3}P_T^{2/3}$ rate has remained either analytically intricate or computationally prohibitive. Baby and Wang (2021, 2022) rely on delicate KKT-based analyses of offline optimal comparator sequences yet still suffer $d^{2/3}$ and $d^{10/3}$ dimension factors for strongly convex and exp-concave losses, respectively; Zhang et al. (2025) tighten the exp-concave dimension factor to linear $d$ via mixability, but require intractable KL projections onto constrained Gaussian mixtures.

Switching regret is a restricted special case of dynamic regret in which the comparator is piecewise constant with few switches, and efficient algorithms with tight switching regret guarantees—such as RESET for convex losses and IRESET for strongly convex and exp-concave losses—already exist. A natural idea is to approximate an arbitrary comparator sequence $\mathbf{u}_{1:T}$ with a deterministic piecewise-constant sequence that only switches when the comparator drifts by more than a tolerance $\varepsilon$. However, although this caps the number of switches at $P_T/\varepsilon$, the approximation error can only be bounded linearly via Lipschitz continuity as $\mathcal{O}(GT\varepsilon)$, which trades off to a suboptimal $\widetilde{\mathcal{O}}(\sqrt{TP_T})$ bound for strongly convex losses rather than the optimal $T^{1/3}P_T^{2/3}$ rate.

The bottleneck is that first-order linear approximation error dominates the trade-off. If one instead constructs an auxiliary random piecewise-constant sequence that equals the true comparator in expectation at every round, and evaluates it on a surrogate loss admitting a quadratic smoothness upper bound, the linear term vanishes in expectation and leaves only a variance-controlled quadratic error $\mathcal{O}(HT\varepsilon^2)$. **Core idea: combine an analysis-only unbiased random comparator sequence with smooth surrogate losses on an enlarged domain to decompose dynamic regret into expected switching regret plus a quadratic approximation error, turning any off-the-shelf switching-regret learner into a computationally efficient, dimension-improved optimal dynamic-regret algorithm.**

## Method

### Overall Architecture
The framework cleanly separates the runtime algorithm from the theoretical reduction. At runtime (Algorithm 1), the learner never constructs the random sequence and never needs to know $P_T$ or the tolerance $\varepsilon$: it simply picks an enlarged Euclidean ball $\mathcal{Y} \supseteq \mathcal{X}$ and an existing switching-regret learner $\mathcal{L}$ according to the loss class. In each round $t$, $\mathcal{L}$ outputs an auxiliary prediction $\mathbf{y}_t \in \mathcal{Y}$, the learner plays its Euclidean projection $\mathbf{x}_t = \Pi_{\mathcal{X}}(\mathbf{y}_t)$ and observes $\nabla f_t(\mathbf{x}_t)$, and then feeds a gradient-corrected smooth surrogate loss $\ell_t$ back to $\mathcal{L}$. In the analysis (Theorem 2), an auxiliary unbiased random sequence $\mathbf{V}_{1:T}$ taking values in $\mathcal{Y}$ bridges the surrogate dynamic regret to the expected switching regret of $\mathcal{L}$ plus an $\mathcal{O}(HT\varepsilon^2)$ approximation error, where $\varepsilon$ is tuned purely on paper.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Switching-Regret Learner L<br/>Outputs y_t in enlarged domain Y"] --> B["Smooth Surrogate Losses with Gradient Correction<br/>Project to x_t and form H-smooth l_t"]
    B -->|"Feed l_t each round to update L"| A
    B -->|"Analysis: l_t regret upper-bounds f_t regret"| C["Unbiased Random Auxiliary Sequence<br/>Build unbiased, low-variance V_1:T for u_1:T"]
    C --> D["Black-Box Switching-to-Dynamic Reduction<br/>Balance expected switching regret and O(HT eps^2)"]
```

### Key Designs

**1. Smooth Surrogate Losses with Gradient Correction: Upper-bounding original regret on an enlarged domain while ensuring quadratic smoothness**

Because the unbiased random sequence can overshoot outside the original feasible set $\mathcal{X} \subseteq B(\mathbf{0}, R)$ into $\mathcal{Y} = B(\mathbf{0}, 2R)$, running the switching-regret learner solely on $\mathcal{X}$ would fail to compete with $\mathbf{V}_{1:T}$. Conversely, running on $\mathcal{Y}$ requires translating regret on the surrogate losses back to the projected decisions $\mathbf{x}_t = \Pi_{\mathcal{X}}(\mathbf{y}_t)$ under the true losses $f_t$. Following Cutkosky (2020), the algorithm computes a corrected gradient $\mathbf{h}_t = \nabla f_t(\mathbf{x}_t) - \mathbf{1}\{c_t < 0\} c_t \mathbf{n}_t$, where $\mathbf{n}_t$ is the unit direction from $\mathbf{x}_t$ to $\mathbf{y}_t$ and $c_t = \langle \nabla f_t(\mathbf{x}_t), \mathbf{n}_t \rangle$, and defines three loss-specific surrogates:
- For $\lambda$-strongly convex losses, $\ell_t^{sc}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y} - \mathbf{y}_t \rangle + \frac{\lambda}{2}\|\mathbf{y} - \mathbf{x}_t\|_2^2$ on $\mathcal{Y} = B(\mathbf{0}, 4G/\lambda)$, which is $\lambda$-strongly convex, $\lambda$-smooth ($H = \lambda$), and has gradient norm at most $9G$.
- For $\alpha$-exp-concave losses, $\ell_t^{\mathrm{exp}}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y} - \mathbf{y}_t \rangle + \frac{\beta}{2}\langle \mathbf{h}_t, \mathbf{y} - \mathbf{y}_t \rangle^2$ with $\beta = \min\{1/(32GR), \alpha/2\}$ on $\mathcal{Y} = B(\mathbf{0}, 1/(16\beta G))$, which is $\beta/4$-exp-concave, $\beta G^2$-smooth ($H = \beta G^2$), and has gradient norm at most $\frac{9}{8}G \le \sqrt{2}G$.
- For general convex losses, the linear surrogate $\ell_t^{cov}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y} - \mathbf{y}_t \rangle$ on $\mathcal{Y} = B(\mathbf{0}, 2R)$ satisfies $H = 0$ (zero quadratic error) and is normalized to $[0,1]$.

All three surrogates satisfy $f_t(\mathbf{x}_t) - f_t(\mathbf{u}) \le \ell_t(\mathbf{y}_t) - \ell_t(\mathbf{u})$ for every $\mathbf{u} \in \mathcal{X}$ alongside $H$-smoothness on $\mathcal{Y}$, preserving the curvature required by the base switching-regret learner while enabling quadratic error control.

**2. Unbiased Random Auxiliary Sequence: Replacing linear deterministic drift with variance-controlled quadratic error**

A deterministic piecewise-constant approximation pays $\mathcal{O}(GT\varepsilon)$ error because its per-round bias can align adversely with every gradient. To cancel this first-order term, Lemma 1 constructs a random sequence $\mathbf{V}_{1:T}$ for any comparator sequence $\mathbf{u}_{1:T}$ and tolerance $0 < \varepsilon \le R$: starting from $\mathbf{V}_1 = \mathbf{u}_1$, for each $t \ge 2$ with step $\bm{\delta}_t = \mathbf{u}_t - \mathbf{u}_{t-1}$, magnitude $\Delta_t = \|\bm{\delta}_t\|_2$, and probability $p_t = \min\{1, \Delta_t/\varepsilon\}$, it updates independently of past coin flips via

$$\mathbf{V}_t = \begin{cases} \mathbf{u}_{t-1} + \bm{\delta}_t / p_t, & \text{with probability } p_t, \\ \mathbf{V}_{t-1}, & \text{with probability } 1 - p_t. \end{cases}$$

When the comparator moves only slightly ($0 < \Delta_t < \varepsilon$), $\mathbf{V}_t$ stays constant with high probability $1 - \Delta_t/\varepsilon$ to save switches, and whenever it does update it overshoots to distance $\varepsilon$ from $\mathbf{u}_{t-1}$ along $\bm{\delta}_t$ (staying inside $\mathcal{Y} = B(\mathbf{0}, 2R)$). This inverse-probability overshoot guarantees three properties simultaneously: exact unbiasedness $\mathbb{E}[\mathbf{V}_t] = \mathbf{u}_t$, uniform variance control $\mathbb{E}[\|\mathbf{V}_t - \mathbf{u}_t\|_2^2] \le \varepsilon^2$ (proven inductively via $W_t = (1-p_t)W_{t-1} + \frac{1-p_t}{p_t}\Delta_t^2 \le (1-p_t^2)\varepsilon^2$), and bounded expected switches $\mathbb{E}[J(\mathbf{V}_{1:T})] \le \sum_{t=2}^T p_t \le P_T/\varepsilon$. Plugging $\mathbf{V}_{1:T}$ into the $H$-smoothness expansion eliminates the inner-product term $\langle \nabla \ell_t(\mathbf{u}_t), \mathbb{E}[\mathbf{V}_t - \mathbf{u}_t] \rangle = 0$ and shrinks the total approximation error from $\mathcal{O}(GT\varepsilon)$ to $\frac{HT\varepsilon^2}{2}$.

**3. Black-Box Switching-to-Dynamic Reduction: Unified theorem that directly inherits switching-regret guarantees**

Combining the smooth surrogate and Lemma 1, Theorem 2 establishes a single master bound for any learner whose switching regret against sequences with $J$ switches is at most $\Phi(T, J)$:

$$\sum_{t=1}^{T}\bigl[\ell_t(\mathbf{y}_t) - \ell_t(\mathbf{u}_t)\bigr] \le \mathbb{E}\bigl[\Phi(T, J(\mathbf{V}_{1:T}))\bigr] + \frac{HT\varepsilon^2}{2},$$

where the expectation is taken solely over the auxiliary randomness of $\mathbf{V}_{1:T}$ with losses and predictions fixed. Because $\varepsilon$ is selected only in the proof (with an elementary diameter bound handling the regime where the optimal $\varepsilon_*$ exceeds the ball radius), the algorithm is automatically adaptive to unknown $P_T$. Instantiating $\mathcal{L}$ with existing switching-regret algorithms without modifying their internal updates directly yields optimal dynamic regret across all three loss classes: IRESET-OGD (Yang et al., 2026) gives $\widetilde{\mathcal{O}}(T^{1/3}P_T^{2/3})$ for strongly convex losses with zero dimension dependence; IRESET-ONS (Yang et al., 2026) gives $\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$ for exp-concave losses, inheriting $d$ solely from ONS without adding any extra dimension factor; and RESET (Pasteris et al., 2024) with $H=0$ and $\varepsilon = R$ recovers $\mathcal{O}(\sqrt{T(1+P_T)})$ for general convex losses via Jensen's inequality.

## Key Experimental Results

### Main Results
This is a purely theoretical and algorithmic paper with no empirical experiments; its main comparative evidence is the theoretical benchmark in Table 1, contrasting dynamic regret bounds and computational efficiency across three loss classes:

| Method | Convex (cvx) | Strongly Convex (str-cvx) | Exp-Concave | Efficient |
|--------|--------------|---------------------------|-------------|-----------|
| Zhang et al. (2018a) | $\mathcal{O}(\sqrt{T(1+P_T)})$ | – | – | Yes |
| Baby and Wang (2021) | – | $\widetilde{\mathcal{O}}(d^{7/3}T^{1/3}P_T^{2/3})$ | $\widetilde{\mathcal{O}}(d^{23/6}T^{1/3}P_T^{2/3})$ | Yes |
| Baby and Wang (2022) | – | $\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$ | $\widetilde{\mathcal{O}}(d^{10/3}T^{1/3}P_T^{2/3})$ | Yes |
| Zhang et al. (2025) | – | – | $\widetilde{\mathcal{O}}(dT^{1/3}P_T^{2/3})$ | No (KL projections) |
| **Ours (Algorithm 1)** | **$\mathcal{O}(\sqrt{T(1+P_T)})$** | **$\widetilde{\mathcal{O}}(T^{1/3}P_T^{2/3})$** | **$\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$** | **Yes** |

### Ablation Study
Across Section 3.2, Footnote 1, and Sections 4.1–4.3, the paper analyzes alternative reduction choices (deterministic vs. unbiased random sequence, strongly adaptive vs. switching-regret learners) alongside the exact configurations for all three loss classes:

| Reduction Variant / Instantiation | Enlarged Domain $\mathcal{Y}$ & Smoothness $H$ | Base Learner $\mathcal{L}$ | Dynamic Regret Bound | Note |
|-----------------------------------|------------------------------------------------|----------------------------|----------------------|------|
| Deterministic sequence (str-cvx) | Original $\mathcal{X}$ (no smooth surrogate) | IRESET-OGD | $\widetilde{\mathcal{O}}(\sqrt{TP_T})$ | Linear $\mathcal{O}(GT\varepsilon)$ error yields suboptimal rate |
| Deterministic sequence (cvx / exp-concave) | Original $\mathcal{X}$ | RESET / IRESET-ONS | $\mathcal{O}(T^{2/3}P_T^{1/3})$ / $\widetilde{\mathcal{O}}(\sqrt{dTP_T})$ | Suboptimal across both classes for the same reason |
| Strongly adaptive learner (cvx alternative) | $B(\mathbf{0}, 2R)$, $H=0$ | $\mathcal{O}(\sqrt{|\mathcal{I}|}\log T)$ SA learner | $\mathcal{O}(\sqrt{T(1+P_T)}\log T)$ | Incurs an extra $\log T$ factor over RESET |
| Ours: Convex (Theorem 5) | $B(\mathbf{0}, 2R)$, $H=0$ | RESET | $\mathcal{O}(G\sqrt{T(R^2+RP_T)})$ | Zero approximation error; $\varepsilon = R$ is optimal |
| Ours: Strongly convex (Theorem 3) | $B(\mathbf{0}, 4G/\lambda)$, $H=\lambda$ | IRESET-OGD | $\mathcal{O}\!\left(\frac{G^2}{\lambda}(1+\log T) + \left(\frac{G^4TP_T^2}{\lambda}\right)^{1/3}(1+\log T)^{4/3}\right)$ | Completely eliminates dimension $d$ dependence |
| Ours: Exp-concave (Theorem 4) | $B(\mathbf{0}, 1/(16\beta G))$, $H=\beta G^2$ | IRESET-ONS | $\mathcal{O}\!\left(\frac{d}{\beta}(1+\log T) + \left(\frac{d^2G^2TP_T^2}{\beta}\right)^{1/3}(1+\log T)^{4/3}\right)$ | Improves $d$ to $d^{2/3}$ without KL projections |

### Key Findings
- **Unbiasedness drives the rate jump**: Switching from a deterministic piecewise-constant sequence to the unbiased random sequence preserves the $\mathcal{O}(P_T/\varepsilon)$ expected switch budget while reducing the approximation error from $\mathcal{O}(GT\varepsilon)$ to $\mathcal{O}(HT\varepsilon^2)$, which is precisely what upgrades curved-loss dynamic regret from $T^{1/2}P_T^{1/2}$ to minimax-optimal $T^{1/3}P_T^{2/3}$.
- **Switching-regret learners beat strongly adaptive substitutes**: Although strongly adaptive regret implies switching regret, instantiating the reduction with an $\mathcal{O}(\sqrt{|\mathcal{I}|}\log T)$ strongly adaptive learner in the convex case introduces a superfluous $\log T$ factor (Footnote 1), whereas RESET matches the exact $\mathcal{O}(\sqrt{T(1+P_T)})$ optimum.
- **Dimension dependence is completely decoupled from the reduction**: The reduction itself adds no factor of $d$; for exp-concave losses, the $d^{2/3}$ dependence comes purely from balancing IRESET-ONS's linear-$d$ switching regret with the quadratic error, meaning future improvements in switching-regret dimension dependence automatically carry over.

## Highlights & Insights
- **Analysis-only randomization keeps the algorithm remarkably simple**: Because $\mathbf{V}_{1:T}$ and the optimal $\varepsilon_*$ exist strictly in the proof, the deployed learner is just a single off-the-shelf switching-regret algorithm paired with Euclidean projection onto $\mathcal{X}$. There is no need to estimate $P_T$, maintain extra meta-layers for dynamic regret, or solve complex distributional projections.
- **Inverse-probability overshoot paired with domain enlargement**: Keeping the random comparator unbiased during small moves inevitably causes it to overshoot outside $\mathcal{X}$; rather than clipping it back (which would reintroduce bias), the paper enlarges the learner's domain to $B(\mathbf{0}, 2R)$ and uses Cutkosky's gradient correction to upper-bound the original regret. This "enlarge for analysis, project and correct at runtime" pairing is an elegant proof technique.
- **Modular blueprint for non-stationary online learning**: The Lemma 1 construction relies only on Euclidean path length and smoothness, making it a promising tool for reducing continuous comparator tracking to discrete switching in adjacent domains such as non-stationary bandits, online control, or switching-cost online optimization.

## Limitations & Future Work
- **No empirical evaluation**: The paper provides complete proofs and theoretical comparisons but no numerical simulations on synthetic or real non-stationary tasks to examine practical constants, per-round runtime, or empirical regret against prior methods.
- **Logarithmic and constant-factor overhead**: For strongly convex and exp-concave losses, the bounds carry $(1+\log T)^{4/3}$ factors inherited from IRESET's $\log^2 T$ switching regret, and the enlarged-domain constructions inflate constants (e.g., surrogate gradient norm up to $9G$ in the strongly convex case and $\beta = \min\{1/(32GR), \alpha/2\}$ in the exp-concave case).
- **Known curvature class and Euclidean projections**: Algorithm 1 requires knowing $R$, $G$, and the curvature type/parameter ($\lambda$ or $\alpha$) upfront to choose the surrogate loss and base learner. Extending the reduction to universal OCO (simultaneously adapting across unknown curvature classes), projection-free settings, or bandit feedback remains an open direction.

## Related Work & Insights
- **vs Baby and Wang (2021, 2022)**: Their approach derives optimal $T^{1/3}P_T^{2/3}$ rates by analyzing the KKT structure of offline optimal comparator sequences, leaving $d^{2/3}$ (strongly convex) and $d^{10/3}$ (exp-concave) dimension dependencies. This paper bypasses offline KKT analyses entirely via a half-page probabilistic construction and tightens both dimension factors to $O(1)$ and $d^{2/3}$.
- **vs Zhang et al. (2025)**: Their mixability-based method improves exp-concave dynamic regret to $\widetilde{\mathcal{O}}(dT^{1/3}P_T^{2/3})$ but requires computationally expensive KL projections onto constrained Gaussian mixtures. This work simultaneously improves the dimension dependence to $d^{2/3}$ and restores computational efficiency using IRESET-ONS with standard Euclidean projection.
- **vs Pasteris et al. (2024) & Yang et al. (2026)**: Those papers establish optimal switching-regret algorithms (RESET and IRESET) for general convex and curved losses, respectively. This paper treats them as unmodified black boxes, showing that switching-regret guarantees are already sufficient to recover optimal dynamic regret.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reducing dynamic regret to switching regret via an analysis-only unbiased random overshoot sequence and smooth surrogate losses is remarkably clean and original.
- Experimental Thoroughness: ⭐⭐⭐ Complete and rigorous theoretical proofs and comparisons, though lacking empirical simulations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition—motivating the failure of deterministic approximations before introducing the unbiased random sequence makes the proof intuitive.
- Value: ⭐⭐⭐⭐⭐ Unifies optimal dynamic regret across convex, strongly convex, and exp-concave losses, improves dimension dependence, and turns future switching-regret advances into immediate dynamic-regret gains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[ICML 2025\] Revisiting Unbiased Implicit Variational Inference](../../ICML2025/optimization/revisiting_unbiased_implicit_variational_inference.md)
- [\[ICLR 2026\] Local Entropy Search over Descent Sequences for Bayesian Optimization](../../ICLR2026/optimization/local_entropy_search_over_descent_sequences_for_bayesian_optimization.md)
- [\[NeurIPS 2025\] The Rich and the Simple: On the Implicit Bias of Adam and SGD](../../NeurIPS2025/optimization/the_rich_and_the_simple_on_the_implicit_bias_of_adam_and_sgd.md)

</div>

<!-- RELATED:END -->
