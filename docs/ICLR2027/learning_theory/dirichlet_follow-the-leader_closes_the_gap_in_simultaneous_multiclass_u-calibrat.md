---
title: >-
  [Paper Note] Dirichlet Follow-the-Leader Closes the Gap in Simultaneous Multiclass U-Calibration
description: >-
  [ICLR 2027][Learning Theory][U-Calibration] A one-line horizon-free Dirichlet Follow-the-Leader forecaster achieves simultaneously optimal 4*sqrt(S_T*T) worst-case pseudo-U-calibration regret and (5/2)*beta*(1+log T) smooth proper-loss regret without dimension gaps.
tags:
  - ICLR 2027
  - Learning Theory
  - U-Calibration
  - Online Learning
  - Proper Scoring Rules
date: 2026-12-19
content_hash: 3e2a14c47913e6f3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/) for clean math rendering, diagrams, and cross-venue search.

# Dirichlet Follow-the-Leader Closes the Gap in Simultaneous Multiclass U-Calibration

**Conference**: ICLR 2027  
**arXiv**: [2608.06656](https://arxiv.org/abs/2608.06656)  
**OpenReview**: [https://openreview.net/forum?id=Nw2Ay81op4](https://openreview.net/forum?id=Nw2Ay81op4)  
**Area**: Learning Theory  
**Keywords**: U-Calibration, Online Learning, Proper Losses, Dirichlet Perturbation, Follow-the-Leader  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/](https://en.papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/)  

## TL;DR
A single parameter-free, horizon-free forecaster that draws each multiclass prediction from $\operatorname{Dir}(c_{t-1})$ on the active simplex face simultaneously attains optimal $4\sqrt{S_T T}\le 4\sqrt{KT}$ expected regret over all bounded proper losses and $\frac{5}{2}\beta(1+\log T)$ regret over all $\beta$-smooth proper losses, closing both dimension gaps left by prior self-concordant perturbations.

## Background & Motivation
Online probabilistic forecasts are frequently consumed by downstream decision-makers whose utility functions are unknown to the forecaster. Proper losses formalize this setting because truthful reporting minimizes expected loss for any given utility. U-calibration asks for one sequence of forecasts that achieves low regret simultaneously under every bounded proper loss, a far stronger requirement than optimizing a fixed score such as Brier loss. In the $K$-class setting, Luo et al. (2024) established the minimax optimal $\Theta(\sqrt{KT})$ worst-case pseudo-U-calibration rate, yet their optimal perturbed-leader forecaster fails to adapt to easier losses and can suffer $\Omega(\sqrt{T})$ regret even on squared loss where Follow-the-Leader (FTL) achieves $O(\log T)$.

Very recently, Frongillo et al. (2026) showed that this conflict is not fundamental: a tailored self-concordant perturbation in prediction space achieves logarithmic regret on smooth proper losses while maintaining sublinear regret on all bounded proper losses. However, their guarantees leave two coupled dimension gaps in the number of classes $K$: the general worst-case rate is $\widetilde{O}(K^{5/4}\sqrt{T})$ instead of $O(\sqrt{KT})$, and the smooth bound carries an extra additive $O(\beta\sqrt{K}\log K)$ penalty. Whether one forecaster can be simultaneously minimax optimal in both regimes remained open.

This paper demonstrates that the apparent tradeoff was purely geometric rather than information-theoretic. Instead of designing specialized self-concordant regularizers or calling an optimization oracle, one can simply apply a fresh Bayesian bootstrap to the observed class counts. **Core idea: sample each prediction independently from $\operatorname{Dir}(c_{t-1})$ restricted to the face of observed classes, using an exact count-deletion identity to telescope the be-the-perturbed-leader term into a nonpositive Jensen gap while one-count total variation controls nonsmooth stability and centered $O(1/t)$ covariance adapts automatically to smooth losses.**

## Method

### Overall Architecture
Consider $T$ rounds of $K$-class online forecasting on the simplex $\Delta_K$ with vertices $e_1, \ldots, e_K$. At round $t$, the forecaster outputs a possibly randomized distribution $P_t \in \Delta_K$, observes an outcome $y_t \in \{e_1, \ldots, e_K\}$, and updates the empirical count vector $c_t = \sum_{s \le t} y_s$. For any proper loss $\ell: \Delta_K \times \{e_i\}_{i=1}^K \to [-1,1]$ with concave Bayes risk $f(p) = \sum_i p_i \ell(p, e_i)$, expected regret against the hindsight empirical distribution $q_T = c_T/T$ is $\operatorname{Reg}_\ell(T) = \mathbb{E}\sum_{t=1}^T \ell(P_t, y_t) - T f(q_T)$, and pseudo-U-calibration error is $\operatorname{PUCal}_T = \sup_{\ell \in \mathcal{L}} \operatorname{Reg}_\ell(T)$.

Algorithm 1 (Dirichlet Follow-the-Leader) is a one-line procedure: predict uniform $P_1 = (1/K, \ldots, 1/K)$ at round 1, and for every $t \ge 2$ draw $P_t \sim \operatorname{Dir}(c_{t-1})$ independently on the active face $\Delta_A$ spanned by observed classes $A = \{i : c_{t-1,i} > 0\}$ (implemented by normalizing independent $\mathrm{Gamma}(c_{t-1,i}, 1)$ draws and setting unobserved coordinates to zero). The algorithm requires no horizon $T$, smoothness constant $\beta$, step size, or optimization oracle, and fresh per-round randomness extends all expected bounds directly to nonanticipating adaptive adversaries (Appendix A). The analysis rests on four tight components: active-face Dirichlet sampling, a loss-uniform count-deletion identity, one-count total-variation stability, and centered-covariance smooth-loss adaptation.

### Key Designs

**1. Active-Face Dirichlet Sampling: A Parameter-Free Bayesian Bootstrap Forecaster**

Adding a fixed uniform prior pseudocount across all $K$ classes would both inflate dimension dependence when many classes never appear and break the exact boundary scaling needed for telescoping. Restricting $\operatorname{Dir}(c_{t-1})$ to the active face $\Delta_A$ of classes observed so far avoids both issues and coincides exactly with Rubin's (1981) Bayesian bootstrap of the historical outcomes.

This choice yields two immediate benefits. First, the worst-case bound naturally tightens to the support-sensitive rate $4\sqrt{S_T T} \le 4\sqrt{\min\{K,T\}T}$, where $S_T$ is the number of distinct classes actually observed. Second, drawing fresh independent randomness at every round places the algorithm in the standard adaptive-adversary reduction for perturbed leaders: conditioning on past history and the realized outcome preserves every one-step expectation bound as long as the adversary cannot peek at the current draw $P_t$.

**2. Count-Deletion Identity: Telescoping the Perturbed-Leader Term for Arbitrary Proper Losses**

Introducing a ghost draw $Q_{t+1} \sim \operatorname{Dir}(c_t)$ decomposes regret into a stability sum $\sum_{t=1}^T \mathbb{E}[\ell(P_t, y_t) - \ell(Q_{t+1}, y_t)]$ plus a be-the-perturbed-leader term $\sum_{t=1}^T \mathbb{E}\ell(Q_{t+1}, y_t) - T f(q_T)$. General bounded proper losses can be nondifferentiable (such as polyhedral or V-shaped scores) and even discontinuous across decision boundaries, making standard smooth potential arguments inapplicable. Lemma 2 resolves this by proving an exact identity for every bounded proper loss: letting $F(\alpha) = \mathbb{E}_{P \sim \operatorname{Dir}(\alpha)} f(P)$ and $n = \sum_i \alpha_i$, for any coordinate with $\alpha_j \ge 1$,

$$\mathbb{E}_{P \sim \operatorname{Dir}(\alpha)} \ell(P, e_j) = n F(\alpha) - (n-1) F(\alpha - e_j).$$

For $\alpha_j > 1$, the proof uses almost-everywhere differentiability of concave $f$ to write $\ell(p, e_j) = f(p) + D_{e_j - p} f(p)$ and integrates by parts along the vector field $v(p) = e_j - p$ on the active face (formalized for nondifferentiable $f$ via smooth mollifiers in Appendix B), where boundary fluxes vanish and Dirichlet normalizer ratios produce the right-hand side. For the singular boundary case $\alpha_j = 1$ where deleting one count drops the face dimension, applying the identity to $\alpha + \varepsilon e_j$ and letting $\varepsilon \downarrow 0$ carefully separates convergence modes: the left-hand Dirichlet law converges in total variation (handling discontinuous bounded $\ell(\cdot, e_j)$), while the deleted-count law converges weakly to the lower-dimensional face (handling $\ell_1$-Lipschitz continuous $f$). Summing over $t=1,\ldots,T$ telescopes the ghost term directly to $T(F(c_T) - f(q_T)) \le 0$ by concavity of $f$ and Jensen's inequality, eliminating any path-length penalty.

**3. One-Count Total-Variation Stability: Coordinate-Adaptive Bounds Closing the $\sqrt{KT}$ Gap**

Once the ghost term vanishes, worst-case regret reduces to bounding the total variation between $\operatorname{Dir}(c_{t-1})$ and $\operatorname{Dir}(c_t)$. Prior self-concordant perturbations incurred an extra $K^{3/4}$ factor because their perturbation scale did not adapt cleanly to individual class counts. Lemma 3 observes that when class $j$ has appeared $m > 0$ times out of $n$ total rounds, the likelihood ratio for adding one count to class $j$ is simply linear in coordinate $p_j$: $\frac{d\operatorname{Dir}(c+e_j)}{d\operatorname{Dir}(c)}(p) = \frac{n p_j}{m}$.

Applying Cauchy–Schwarz with the exact Beta marginal variance immediately yields a dimension-free, per-class stability bound:

$$\operatorname{TV}(\operatorname{Dir}(c), \operatorname{Dir}(c+e_j)) \le \frac{1}{2}\sqrt{\frac{n-m}{m(n+1)}} \le \frac{1}{2\sqrt{m}}.$$

For $b = n-m > 0$, direct integration at the crossing $p_j = m/n$ also gives the closed-form value $\frac{(m/n)^m(1-m/n)^b}{mB(m,b)}$. Since $\ell \in [-1,1]$, each repeat appearance of class $j$ contributes at most $2\operatorname{TV} \le 1/\sqrt{m}$, while each class's first appearance contributes at most $2$. Summing $1/\sqrt{m}$ separately within each observed class $i$ (count $N_i$) and applying Cauchy–Schwarz across the $S_T$ active classes gives $\operatorname{Reg}_\ell(T) \le 2S_T + 2\sum_{i: N_i > 0} \sqrt{N_i} \le 4\sqrt{S_T T} \le 4\sqrt{KT}$.

**4. Centered Covariance and One-Sided Smooth FTL: Dimension-Free $O(\beta \log T)$ Adaptation**

The exact same Dirichlet distribution adapts to smooth proper losses because its first two moments match empirical FTL: for every $t \ge 2$, $\mathbb{E}P_t = q_{t-1}$ and $\mathbb{E}\|P_t - q_{t-1}\|_2^2 = \frac{1-\|q_{t-1}\|_2^2}{t} \le \frac{1}{t}$ (with covariance $\frac{\operatorname{diag}(q_{t-1}) - q_{t-1}q_{t-1}^\top}{t}$). Under the one-sided $\beta$-smoothness condition $\ell(q,y)-\ell(p,y) \le \langle \nabla_p \ell(p,y), q-p \rangle + \frac{\beta}{2}\|q-p\|_2^2$, zero-mean centering cancels the first-order term completely, bounding the expected perturbation cost relative to FTL by $\frac{\beta}{2t}$ at round $t$ and $\frac{\beta}{2}(H_T - 1)$ in total.

To avoid silently assuming that one-sided smoothness implies full gradient Lipschitzness, Lemma 4 supplies a self-contained $2\beta H_T$ regret bound for empirical FTL under the one-sided definition alone. Using propriety and boundary differentiability, the proof shows every tangent derivative of $\ell(\cdot, e_j)$ at vertex $e_j$ is zero, then invokes $\beta$-semiconcavity along the segment from $q_{t-1}$ to $e_j$ to bound the one-step FTL update cost by $\frac{2\beta}{t}$. Combining this with the standard be-the-leader inequality and the perturbation cost yields $\operatorname{Reg}_\ell(T) \le \frac{5}{2}\beta H_T \le \frac{5}{2}\beta(1 + \log T)$ with zero dependence on $K$.

## Key Experimental Results

This is a purely theoretical paper with no large-scale empirical benchmark evaluation; the tables below summarize the main theoretical regret comparison against prior methods and the analytical breakdown alongside Appendix C numerical sanity checks.

### Main Results

| Method / Lower Bound | Worst-Case Bounded Proper ($\operatorname{PUCal}_T$) | $\beta$-Smooth Proper Regret | Tuning / Scope Notes |
|---|---|---|---|
| **Dirichlet FTL (Ours)** | **$4\sqrt{S_T T} \le 4\sqrt{\min\{K,T\}T}$** | **$\frac{5}{2}\beta H_T \le \frac{5}{2}\beta(1+\log T)$** | Horizon-free, parameter-free, no oracle |
| Self-Concordant Perturbation (Frongillo et al., 2026) | $\widetilde{O}(K^{5/4}\sqrt{T})$ | $O(\beta\log T + \beta\sqrt{K}\log K)$ | Also handles log-barrier-smooth losses |
| Optimal Pseudo-U-Cal (Luo et al., 2024) | $\Theta(\sqrt{KT})$ | $\Omega(\sqrt{T})$ (non-adaptive) | Optimal worst-case, fails to adapt to smooth scores |
| Empirical FTL (Baseline) | $\Omega(T)$ (fails on nonsmooth) | $\le 2\beta H_T$ (Lemma 4) | Deterministic, vulnerable to V-shaped losses |
| Information-Theoretic Lower Bounds (Luo et al., 2024) | $\Omega(\sqrt{KT})$ ($K \le T$, V-shaped) | $\Omega(\log T)$ (squared loss) | Matches both rates up to universal constants |

### Ablation Study

| Component / Verification Scope | Bound / Outcome | Note |
|---|---|---|
| Ghost Perturbed-Leader Term (Lemma 2) | $T(F(c_T) - f(q_T)) \le 0$ | Exact telescoping via count-deletion identity + Jensen |
| One-Count Stability (Lemma 3) | $\operatorname{TV} \le \frac{1}{2\sqrt{m}}$; total $\le 4\sqrt{S_T T}$ | $2S_T$ from first appearances + $2\sum \sqrt{N_i}$ from repeats |
| Centered Perturbation Overhead (Eq. 9) | $\sum_{t=2}^T \frac{\beta}{2t} = \frac{\beta}{2}(H_T - 1)$ | Mean $q_{t-1}$ cancels linear term; variance $\le 1/t$ |
| One-Sided Smooth FTL Bound (Lemma 4) | $\le 2\beta H_T$ | Proved via vertex stationarity and semiconcavity |
| Adaptive Adversary Extension (Appendix A) | Identical constants and rates | Holds for nonanticipating adversaries via fresh draws |
| Numerical Sanity Checks (Appendix C) | All identities and bounds verified | Covers Brier, spherical, binary V-shaped, polyhedral, and all binary sequences $T \le 8$ |

### Key Findings
- **The count-deletion identity is the unifying linchpin**: It collapses the be-the-perturbed-leader term directly into a nonpositive Jensen gap without any path-length penalty, allowing two elementary local geometric facts—one-count TV and centered covariance—to govern global regret across both regimes.
- **Support-sensitive adaptivity comes for free**: Restricting the Dirichlet draw to observed classes automatically sharpens the worst-case bound from $4\sqrt{KT}$ to $4\sqrt{S_T T}$, giving substantial gains when the alphabet $K$ is large but only $S_T \ll K$ outcomes appear.
- **Small explicit constants with zero hyperparameters**: Achieving universal constants of $4$ and $5/2$ without knowing $T$, $\beta$, or any learning rate makes the algorithm remarkably clean both theoretically and computationally.

## Highlights & Insights
- **Classical sampling solves a modern open problem**: A one-line Bayesian bootstrap draw ($P_t \sim \operatorname{Dir}(c_{t-1})$) simultaneously eliminates the $K^{3/4}$ worst-case gap and the $\sqrt{K}\log K$ smooth-loss gap left by intricate self-concordant perturbations.
- **Sharp separation of TV vs. weak convergence at face boundaries**: Handling the singular $\alpha_j = 1$ count-deletion case by pairing total-variation convergence on the possibly discontinuous loss side with weak convergence on the Lipschitz-continuous Bayes risk side makes the proof fully rigorous across all bounded proper losses.
- **Broader lesson on simplex perturbation geometry**: Count-adaptive Dirichlet noise naturally matches both boundary discontinuities and interior Euclidean curvature on the simplex, offering a promising template for related universal-downstream problems such as multiclass calibration and swap regret.

## Limitations & Future Work
- **Pseudo-U-calibration rather than true U-calibration**: Theorem 1 controls $\sup_{\ell \in \mathcal{L}} \mathbb{E}\operatorname{Reg}_\ell$, not $\mathbb{E}\sup_{\ell \in \mathcal{L}} \operatorname{Reg}_\ell$ with the supremum inside the expectation over the infinite class of all proper losses; the latter requires uniform complexity control or high-probability techniques.
- **No guarantee for log-barrier-smooth losses**: Unlike Frongillo et al. (2026), the paper does not cover losses that are smooth relative to a log barrier, where Euclidean Dirichlet covariance is not necessarily the right local metric.
- **Purely theoretical scope**: Beyond the supplementary verification script in Appendix C (including exhaustive binary checks up to $T=8$), there is no empirical evaluation on practical multiclass forecasting benchmarks; extending the analysis to unbounded proper scores such as log loss and to high-probability bounds remains open.

## Related Work & Insights
- **vs Frongillo et al. (2026)**: Their self-concordant perturbation was the first to achieve simultaneous smooth/nonsmooth adaptation and also covers log-barrier-smooth losses, but suffers $\widetilde{O}(K^{5/4}\sqrt{T})$ worst-case and $O(\beta\sqrt{K}\log K)$ extra smooth regret; Dirichlet FTL closes both dimension gaps with a simpler parameter-free algorithm, while leaving log-barrier smoothness open.
- **vs Luo et al. (2024)**: They established the optimal $\Theta(\sqrt{KT})$ multiclass pseudo-U-calibration rate and V-shaped lower bound, yet their worst-case optimal forecaster can incur $\Omega(\sqrt{T})$ regret on squared loss; this work retains optimal $4\sqrt{KT}$ (and $4\sqrt{S_T T}$) worst-case regret while gaining $O(\beta \log T)$ smooth adaptivity.
- **vs Bayesian Bootstrap & Posterior Sampling (Rubin, 1981; Lyddon et al., 2019; Watanabe et al., 2013)**: Dirichlet-weighted resampling and zero-prior posterior sampling are classical in statistics and universal coding under log loss, but prior literature did not provide adversarial regret bounds uniform over unknown proper losses; the novelty here lies in the loss-uniform count-deletion identity and simultaneous regret analysis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Closes both open dimension gaps in simultaneous multiclass U-calibration via an unexpected, exact count-deletion identity for one-line Dirichlet sampling.
- Experimental Thoroughness: ⭐⭐⭐ Rigorous theory backed by Appendix C numerical sanity checks across multiple proper losses, though lacking empirical experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally concise, crystal clear, and mathematically self-contained, including subtle boundary and nondifferentiability details.
- Value: ⭐⭐⭐⭐⭐ Establishes an optimal, zero-hyperparameter benchmark forecaster and illuminates the exact simplex geometry behind simultaneous adaptation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Dimension-Free Decision Calibration for Nonlinear Loss Functions](../../ICLR2026/learning_theory/dimension-free_decision_calibration_for_nonlinear_loss_functions.md)
- [\[ICLR 2026\] Smooth Calibration Error: Uniform Convergence and Functional Gradient Analysis](../../ICLR2026/learning_theory/smooth_calibration_error_uniform_convergence_and_functional_gradient_analysis.md)
- [\[ICLR 2026\] Practical Estimation of the Optimal Classification Error with Soft Labels and Calibration](../../ICLR2026/learning_theory/practical_estimation_of_the_optimal_classification_error_with_soft_labels_and_ca.md)
- [\[ICLR 2026\] Trained on Tokens, Calibrated on Concepts: The Emergence of Semantic Calibration in LLMs](../../ICLR2026/learning_theory/trained_on_tokens_calibrated_on_concepts_the_emergence_of_semantic_calibration_i.md)
- [\[ICLR 2026\] Theoretical Modeling of Large Language Model Self-Improvement Training Dynamics Through Solver-Verifier Gap](../../ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_.md)

</div>

<!-- RELATED:END -->
