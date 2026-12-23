---
title: >-
  [Paper Note] Universal Online Convex Optimization With Delayed Feedback
description: >-
  [ICLR 2027][Learning Theory][Online Convex Optimization] First universal delayed OCO algorithm adapting to convex, strongly convex, and exp-concave losses via Delayed ML-Prod and Delay-Accounting ONS.
tags:
  - ICLR 2027
  - Learning Theory
  - Online Convex Optimization
  - Delayed Feedback
  - Universal Online Learning
date: 2026-12-19
content_hash: 196c51dfc8d9cea3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/universal_online_convex_optimization_with_delayed_feedback/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/universal_online_convex_optimization_with_delayed_feedback/) for clean math rendering, diagrams, and cross-venue search.

# Universal Online Convex Optimization With Delayed Feedback

**Conference**: ICLR 2027  
**arXiv**: [2610.28058](https://arxiv.org/abs/2610.28058)  
**OpenReview**: [https://openreview.net/forum?id=zUJXO6EKSo](https://openreview.net/forum?id=zUJXO6EKSo)  
**Area**: Learning Theory  
**Keywords**: online convex optimization, delayed feedback, universal algorithm, second-order meta-learning, exp-concave losses  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/universal_online_convex_optimization_with_delayed_feedback/](https://en.papernotes.org/ICLR2027/learning_theory/universal_online_convex_optimization_with_delayed_feedback/)  

## TL;DR
This paper introduces the first universal online convex optimization algorithm for delayed feedback that adapts simultaneously to general convex, strongly convex, and exp-concave losses without knowing the curvature class or parameters in advance, combining a new second-order Delayed ML-Prod meta-learner with an improved Delay-Accounting ONS base learner that tightens exp-concave logarithmic delay dependence from $d_{\max}$ to $\sigma_{\max}$.

## Background & Motivation
Online convex optimization (OCO) is a foundational framework for sequential decision making whose optimal regret rate depends sharply on loss curvature: general convex losses admit a minimax rate of $\Theta(\sqrt{T})$, whereas strongly convex and exp-concave losses allow fast $\Theta(\log T)$ rates. Under immediate feedback, universal OCO algorithms such as MetaGrad and Maler show that a single learner can automatically attain the right rate without prior knowledge of the loss class or curvature parameters $\lambda, \alpha$. In practical settings such as distributed asynchronous optimization and online advertising conversion prediction, however, gradient feedback is delayed by an unknown number of rounds $d_t$, so $g_t = \nabla f_t(x_t)$ arrives only at the end of round $t + d_t$. Existing delayed OCO algorithms—such as Delayed OGD, Delayed FTRL, and Delayed ONS—confirm that curvature still accelerates learning under delays, yet all curvature-exploiting methods require knowing the loss class and curvature parameter beforehand.

Achieving universality under delayed feedback faces two structural obstacles. First, universal OCO relies on a second-order excess-loss meta-learner like ML-Prod so that curvature can absorb the aggregation cost; however, ML-Prod's log-potential telescoping argument critically requires applying round-$t$'s feedback to the exact weight vector that produced round-$t$'s prediction. When feedback arrives late, updating the current weights breaks total-mass conservation, whereas updating the stale historical weights breaks telescoping. Simply wrapping a non-delayed universal learner inside the black-box BOLD reduction degrades the general convex bound to $\mathcal{O}(\sqrt{\sigma_{\max}^{+} T})$ (much looser than $\mathcal{O}(\sqrt{T + d_{\mathrm{tot}}})$) and forfeits the $\sqrt{d_{\mathrm{tot}}}$ branch on curved losses. Second, on the base-learner side, the state-of-the-art Delayed ONS of Qiu et al. (2025) still pays $d_{\max} n \log T$ in its logarithmic branch, lagging behind the tighter $\sigma_{\max}$ dependence (maximum concurrently missing observations) already achieved for strongly convex losses.

Drawing inspiration from the historical weight-reservation principle of Banker-OMD, this work extends a single bookkeeping mechanism—reserving a dedicated fraction of historical state for each unresolved round and returning it to a shared pool upon feedback arrival—to both expert aggregation and second-order Newton updates. **Core idea: pair a dynamically pruned, second-order Delayed ML-Prod meta-learner with a quadratic-surrogate bookkeeping Delay-Accounting ONS base learner to aggregate delayed base algorithms over three curvature-specific surrogates, attaining near-optimal universal regret across all three loss classes under unknown delays.**

## Method

### Overall Architecture
The universal framework (Algorithm 3) adopts a two-level meta-and-base architecture driven by a unified bookkeeping mechanism for unresolved rounds. At each round $t$, it runs three families of delayed base learners: Delayed FTRL over a geometric grid $\Lambda$ of candidate strong-convexity parameters $\widehat{\lambda}$, Delay-Accounting ONS over a geometric grid $\mathcal{B}$ of candidate exp-concavity parameters $\widehat{\beta}$, and Delayed OGD for general convex losses. Each base instance is paired with $\lceil \log_2 T \rceil + 1$ meta-learning rates $\eta_j = 2^{-j}$ to form $\mathcal{O}(\log^2 T)$ meta-experts. Delayed ML-Prod combines the shared residual weight pool with released fractions of unresolved historical weights to form the distribution $q_t$ and play the mixed decision $x_t = \sum_h q_t^h x_t^h$. Whenever delayed gradients $\{g_s : s \in \mathcal{F}_t\}$ arrive at the end of round $t$, the algorithm uses the stored master predictions $x_s$ to reconstruct both the normalized excess losses $r_s^h$ and the three families of surrogate losses, updating Delayed ML-Prod and every base learner in lockstep.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Three Delayed Base-Learner Families<br/>Delayed OGD / Delayed FTRL / Delay-Accounting ONS"] --> B["Multi-Curvature Surrogates & Grid Pairing<br/>Construct O(log^2 T) meta-experts"]
    B --> C["Delayed ML-Prod Bookkeeping & Prediction<br/>Dynamic pruning + shared/reserved weights -> q_t"]
    C --> D["Play Mixed Decision x_t = sum_h q_t^h x_t^h"]
    D -->|Delayed gradients g_s arrive at round t| E["Reconstruct Excess Losses r_s^h &<br/>SC / EC / Linear Surrogate Losses"]
    E -->|Update & return reserved weights w_s| C
    E -->|Feed base learners incl. quadratic bookkeeping| A
```

### Key Designs

**1. Delayed ML-Prod Bookkeeping & Prediction: restoring second-order excess-loss telescoping under delays**

Standard ML-Prod breaks under delayed feedback because total-mass conservation and log-potential telescoping become mutually incompatible: applying delayed excess loss $r_\tau^h$ to the current weight $w_t$ violates $\sum_h \eta_h w_t^h r_\tau^h = 0$, while applying it to the historical weight $w_\tau$ breaks the telescoping log-ratio sum. To resolve this, Algorithm 1 maintains a unit-mass bookkeeping invariant $S_t + \sum_{\tau \in m_t} a_{\tau,t-1} = 1$: a shared pool holds mass $S_t$ associated with residual vector $F_t$, while each pending round $\tau \in m_t$ reserves mass $a_{\tau,t-1}$ tied to the historical weight vector $w_\tau$ that generated its prediction. At round $t$, the algorithm sets $a_{t,t} = 1/(1+|m_t|)$, tightens every pending round's reservation to $a_{\tau,t} = \min\{a_{\tau,t-1}, a_{t,t}\}$, and averages the shared pool $F_t$ with the released increments $\delta_{\tau,t} = a_{\tau,t-1} - a_{\tau,t}$ to form $w_t$.

When round $\tau$'s feedback arrives at $t = \tau + d_\tau$, its remaining reservation equals $a_{\tau,t} = 1/\chi_\tau$, where $\chi_\tau = 1 + \max_{s \in I_\tau} |m_s|$ is one plus the peak missing count over its delay interval. The algorithm applies a rescaled Prod update directly to the historical vector $w_\tau$, setting $u_{\tau,t}^h = w_\tau^h (1 + (\eta_h / a_{\tau,t}) r_\tau^h)$, and returns $a_{\tau,t} u_{\tau,t}$ to the shared pool $F_{t+1}$. This preserves exact mass conservation (since $\sum_h \eta_h w_\tau^h r_\tau^h = 0$) and telescopes within a single potential $\Phi_t^h = S_t \log(F_t^h / S_t) + \sum_{\tau \in m_t} a_{\tau,t-1} \log w_\tau^h$. Because $\sigma_{\max}^{+}$ is unknown a priori, Algorithm 1 dynamically retires any meta-expert violating $\eta_h (1 + |m_t|) \le 1$ at the start of each round, ensuring $\eta_h r_\tau^h / a_{\tau,t} \ge -1/2$ for all surviving experts and yielding the $\chi_t$-weighted second-order guarantee:

$$\sum_{t=1}^{T} r_t^h \le \frac{\log(1/\rho^h)}{\eta_h} + \eta_h \sum_{t=1}^{T} \chi_t (r_t^h)^2$$

By Lemma 1, $\sum_t \chi_t (r_t^h)^2$ is simultaneously upper-bounded by $(T + 2d_{\mathrm{tot}}) \max_t (r_t^h)^2$ (giving the total-delay rate for general convex losses) and by $\sigma_{\max}^{+} \sum_t (r_t^h)^2$ (preserving the quadratic structure needed for curvature absorption).

**2. Delay-Accounting ONS: lifting historical bookkeeping to quadratic surrogates to replace $d_{\max}$ with $\sigma_{\max}$**

For exp-concave losses with known curvature, the Delayed ONS of Qiu et al. (2025) achieves $\mathcal{O}(n\log T + \min\{d_{\max} n\log T, \sqrt{d_{\mathrm{tot}}}\})$, which suffers when a single outlier delay makes $d_{\max} \gg \sigma_{\max}$. Algorithm 2 transfers the exact same fractional bookkeeping from scalar expert weights $w_\tau$ to historical quadratic surrogate objectives $H_\tau(x)$. The shared pool maintains an aggregated quadratic $F_t(x)$ while each unresolved round $\tau \in m_t$ reserves a fraction $a_{\tau,t-1}$ of $H_\tau(x)$; at round $t$, released fractions $\delta_{\tau,t}$ are combined with $F_t(x)$ plus incremental regularization $\frac{\eta_{t-1}-\eta_{\tau-1}}{2}\|x - x_\tau\|_2^2$ to form $H_t(x)$, and the learner plays $x_t = \arg\min_{x \in \mathcal{X}} H_t(x)$.

Upon receiving $g_\tau$ at round $t = \tau + d_\tau$, the algorithm updates $H_\tau(x)$ with rescaled linear and rank-one quadratic terms $\frac{1}{a_{\tau,t}}\langle g_\tau, x \rangle + \frac{\beta}{2a_{\tau,t}}\langle g_\tau, x - x_\tau \rangle^2$ and incremental regularization to obtain $U_\tau(x)$, then merges $a_{\tau,t} U_\tau(x)$ back into $F_{t+1}(x)$. Replacing scalar log-weights with log-determinants of Hessians allows the delayed updates to telescope with delay penalty $1/a_{t,t+d_t} = \chi_t \le \sigma_{\max}^{+}$, eliminating $d_{\max}$ entirely. Combined with the delay-adaptive regularization schedule

$$\eta_t = \eta_0 + \min\left\{\frac{\sigma_t n}{2\beta D^2}\log\left(1 + t + \frac{\beta G D t}{n}\right),\, \frac{G}{D}\sqrt{1 + \sum_{s=1}^{t}|m_s|}\right\},$$

the analysis splits delay error into a $\sigma_\tau$-controlled prefix and a $\sum_{t=\tau+1}^T |m_t|/\eta_t$ suffix, optimizing the split point $\tau$ to prove $\mathcal{O}\big(\frac{1}{\beta}[n\log T + \min\{\sigma_{\max} n\log T, \sqrt{d_{\mathrm{tot}}}\}]\big)$ regret.

**3. Multi-Curvature Surrogates & Grid Pairing: adapting to all three unknown loss classes in one learner**

Because the learner observes only first-order gradients $g_t = \nabla f_t(x_t)$ and does not know the loss class or curvature parameter, Algorithm 3 feeds each base-learner family a surrogate anchored at the master decision $x_t$: Delayed FTRL runs on strongly convex surrogates $f_t^{\widehat{\lambda}}(x) = \langle g_t, x \rangle + \frac{\widehat{\lambda}}{2}\|x - x_t\|_2^2$ over the geometric grid $\Lambda = \{(2G/D)2^{-k}\}_{k=0}^J$; Delay-Accounting ONS runs on exp-concave surrogates $f_t^{\widehat{\beta}}(x) = \langle g_t, x \rangle + \frac{\widehat{\beta}}{2}\langle g_t, x - x_t \rangle^2$ with internal curvature $\widetilde{\beta} = \widehat{\beta}/4$ over $\mathcal{B} = \{(1/(8GD))2^{-k}\}_{k=0}^J$; and Delayed OGD runs on linear surrogates $f_t^{\mathrm{CVX}}(x) = \langle g_t, x \rangle$.

This construction has two key properties. First, when $g_s$ arrives with delay, every surrogate loss can be reconstructed on the spot from $(g_s, x_s)$ with zero additional delay. Second, for any true curvature parameter above the grid floor, some grid point approximates it within a factor of $2$ (and below the floor, the general convex bound already dominates). Total regret then decomposes into a base-regret term $E_T^h$ on the surrogate and a meta-regret term $M_T^h$ carrying a negative quadratic curvature term, which cancels the $\sqrt{\sigma_{\max}^{+} H_\rho \sum_t (z_t^h)^2}$ second-order meta-regret via $a\sqrt{s} - \frac{c}{2}s \le \frac{a^2}{2c}$ and leaves only an $\mathcal{O}(\sigma_{\max} \log\log T)$ aggregation overhead.

### A Worked Example
Suppose at the start of round $t$ there are $|m_t| = 3$ unresolved past rounds whose reserved fractions $a_{\tau,t-1}$ and the shared pool mass $S_t$ sum to $1$. Delayed ML-Prod first retires any meta-expert with $\eta_h > 1/4$, sets the new reservation $a_{t,t} = 1/4$, and caps any pending round whose previous reservation exceeded $1/4$ (say, $1/2$) down to $1/4$. The released surplus $\delta_{\tau,t} = 1/4$ is mixed with $F_t$ to form $w_t$ and play $x_t$. If one pending round $\tau$'s gradient $g_\tau$ arrives at the end of round $t$, the meta-learner updates its frozen historical vector $w_\tau$ using the rescaled step $4\eta_h$, returns $\frac{1}{4} u_{\tau,t}$ to the shared pool $F_{t+1}$, and passes the reconstructed surrogates from $(g_\tau, x_\tau)$ to Delayed OGD, Delayed FTRL, and Delay-Accounting ONS.

## Key Experimental Results
This is a purely theoretical paper with no numerical experiments or empirical ablations; its validation consists of formal regret theorems and systematic comparisons against prior delayed OCO bounds. Below we summarize the main theoretical comparison (Table 1 in the paper) and a structural comparison across delay regimes and algorithmic alternatives.

### Main Results
The table below compares regret bounds for OCO with delayed feedback across all three loss classes (problem-dependent scale factors omitted; $\widehat{\mathcal{O}}(\cdot)$ suppresses factors polynomial in $\log\log T$; note $\sigma_{\max} \le \min\{d_{\max}, \sqrt{2 d_{\mathrm{tot}}}\}$):

| Method | Loss Class | Prior Curvature Needed | Regret Bound | Gain vs. Prior SOTA |
|--------|------------|------------------------|--------------|---------------------|
| Quanrud & Khashabi (2015) | Convex | No (convex only) | $\mathcal{O}(\sqrt{T + d_{\mathrm{tot}}})$ | General convex baseline |
| Wan et al. (2022); Wu et al. (2024) | Strongly convex | Yes | $\mathcal{O}((d_{\max}+1)\log T)$ | Depends on $d_{\max}$ |
| Qiu et al. (2025) | Strongly convex | Yes | $\mathcal{O}(\log T + \min\{\sigma_{\max}\log T, \sqrt{d_{\mathrm{tot}}}\})$ | Tightens $d_{\max}$ to $\sigma_{\max}$ with $\sqrt{d_{\mathrm{tot}}}$ branch |
| Qiu et al. (2025) | Exp-concave | Yes | $\mathcal{O}(n\log T + \min\{d_{\max} n\log T, \sqrt{d_{\mathrm{tot}}}\})$ | Logarithmic branch still scales with $d_{\max}$ |
| Ours: Delay-Accounting ONS (Thm 4.1) | Exp-concave | Yes | $\mathcal{O}(n\log T + \min\{\sigma_{\max} n\log T, \sqrt{d_{\mathrm{tot}}}\})$ | Replaces $d_{\max}$ with $\sigma_{\max}$ in exp-concave OCO |
| Ours: Universal OCO (Thm 4.2) | Convex | No | $\widehat{\mathcal{O}}(\sqrt{T + d_{\mathrm{tot}}})$ | Matches optimal delayed convex rate up to $\sqrt{\log\log T}$ |
| Ours: Universal OCO (Thm 4.2) | Strongly convex | No | $\widehat{\mathcal{O}}(\log T + \min\{\sigma_{\max}\log T, \sqrt{d_{\mathrm{tot}}}\})$ | Curvature-free, adding only $\sigma_{\max}\log\log T$ overhead |
| Ours: Universal OCO (Thm 4.2) | Exp-concave | No | $\widehat{\mathcal{O}}(n\log T + \min\{\sigma_{\max} n\log T, \sqrt{d_{\mathrm{tot}}}\})$ | Curvature-free and improves over known-curvature Delayed ONS |

### Ablation Study
In place of empirical ablations, the table below summarizes theoretical comparisons against the black-box BOLD reduction, the zero-delay specialization, and heavy-tailed outlier delays:

| Config / Regime | General Convex Bound | Curved Loss Bound (e.g., Strongly Convex) | Theoretical Note |
|-----------------|----------------------|-------------------------------------------|------------------|
| Full Universal Framework (Alg 3) | $\mathcal{O}(GD\sqrt{(T+d_{\mathrm{tot}})\log\log T} + GD\sigma_{\max}\log\log T)$ | $\mathcal{O}(\frac{G^2}{\lambda}[\log T + \min\{\sigma_{\max}\log T, \sqrt{d_{\mathrm{tot}}}\} + \sigma_{\max}\log\log T])$ | Preserves both $d_{\mathrm{tot}}$ and $\sigma_{\max}$ dependencies |
| Black-box BOLD Reduction | $\mathcal{O}(\sqrt{\sigma_{\max}^{+} T})$ | $\mathcal{O}(\sigma_{\max}^{+} \log T)$ | Degrades convex rate and loses the $\sqrt{d_{\mathrm{tot}}}$ branch entirely |
| Zero-Delay Specialization ($d_{\mathrm{tot}}=\sigma_{\max}=0$) | $\mathcal{O}(GD\sqrt{T\log\log T})$ | $\mathcal{O}(\frac{G^2}{\lambda}\log T)$ | Recovers optimal non-delayed universal rates of MetaGrad/Maler/Zhang et al. (2022) |
| Outlier Long Delay ($d_{\max} \gg \sigma_{\max}$) | Unaffected by $d_{\max}$ directly | Exp-concave branch drops from $d_{\max} n\log T$ to $\sigma_{\max} n\log T$ | Main regime where Delay-Accounting ONS outperforms Qiu et al. (2025) |

### Key Findings
- **The $\chi_t$-weighted second-order bound bridges all three regimes**: Lemma 1 bounds $\sum_t \chi_t (r_t^h)^2$ by both $(T+2d_{\mathrm{tot}})\max_t (r_t^h)^2$ and $\sigma_{\max}^{+}\sum_t (r_t^h)^2$, allowing a single meta-algorithm to recover total-delay convex rates and curvature-absorbed logarithmic rates simultaneously.
- **Black-box delayed reductions are strictly suboptimal for universal OCO**: Running BOLD on a non-delayed universal learner requires up to $\sigma_{\max}^{+}$ independent copies, inflates general convex regret to $\mathcal{O}(\sqrt{\sigma_{\max}^{+} T})$, and lacks any mechanism to recover the $\mathcal{O}(\sqrt{d_{\mathrm{tot}}})$ branch when $\sigma_{\max}^{+}$ is large.
- **Fractional historical bookkeeping transfers across geometries**: The exact same reservation schedule $a_{\tau,t} = 1/(1 + \max_{\tau \le s \le t}|m_s|)$ supports both multiplicative log-potential telescoping on the simplex (Delayed ML-Prod) and Hessian log-determinant telescoping in quadratic space (Delay-Accounting ONS).

## Highlights & Insights
- **Restoring mass conservation and telescoping simultaneously via a shared-plus-reserved pool**: Instead of mutating current weights with stale gradients, Delayed ML-Prod freezes each pending round's historical weight $w_\tau$ under the invariant $S_t + \sum_{\tau \in m_t} a_{\tau,t-1} = 1$ and rescales its update by $1/a_{\tau,t}$ upon arrival. This cleanly extends Banker-OMD's dual-space weighting idea to multiplicative-weight aggregation and second-order Newton methods.
- **Parameter-free online expert retirement for unknown $\sigma_{\max}^{+}$**: Because the maximum pending count is unknown beforehand, large meta-learning rates could violate the Prod bound condition $\eta_h r_\tau^h / a_{\tau,t} \ge -1/2$. Dynamically retiring experts with $\eta_h (1 + |m_t|) > 1$ keeps every surviving expert valid without restarts or doubling tricks.
- **Sharpening known-curvature exp-concave delayed OCO as a byproduct**: Applying the same bookkeeping to quadratic ONS surrogates with a prefix/suffix-balancing regularizer $\eta_t$ tightens the logarithmic delay dependence from $d_{\max}$ to $\sigma_{\max}$ and offers a reusable template for other delayed second-order or ellipsoidal-potential online learners.

## Limitations & Future Work
- **$\mathcal{O}(\log^2 T)$ meta-expert overhead**: Pairing each of the $\mathcal{O}(\log T)$ curvature-grid base learners with $\mathcal{O}(\log T)$ meta-learning rates produces $(2J+3)(J+1) = \mathcal{O}(\log^2 T)$ meta-experts. As the authors note, an adaptive learning-rate variant of Delayed ML-Prod could eliminate one $\mathcal{O}(\log T)$ factor.
- **Dependence on feedback timestamps and known $G, D, T$**: Each delayed gradient must carry its originating timestamp $\tau$ so the algorithm can look up the matching historical weight $w_\tau$, quadratic surrogate $H_\tau$, and master decision $x_\tau$; grid construction and loss scaling also assume known $G, D, T$. Removing timestamp knowledge is explicitly left as an open problem.
- **Memory/compute cost and lack of empirical evaluation**: Bookkeeping requires storing all pending historical weight vectors and quadratic objectives (memory scaling with $\sigma_{\max}$), and each ONS base learner solves a projected quadratic program per round; furthermore, no synthetic or real-world experiments are provided to verify constant factors or runtime behavior.

## Related Work & Insights
- **vs Qiu et al. (2025)**: They introduced known-curvature Delayed FTRL ($\sigma_{\max}$-dependent for strongly convex losses) and Delayed ONS ($d_{\max}$-dependent in the logarithmic branch for exp-concave losses); this paper reuses their Delayed FTRL, improves Delayed ONS from $d_{\max}$ to $\sigma_{\max}$, and unifies all three loss classes into a single curvature-agnostic algorithm via Delayed ML-Prod.
- **vs Zhang et al. (2022) / MetaGrad (Van Erven, 2016) / Maler (Wang et al., 2020)**: These universal OCO frameworks assume immediate feedback and use standard ML-Prod or multi-rate ensembles to absorb curvature; this paper generalizes that paradigm to arbitrary unknown delays while recovering their optimal rates up to $\log\log T$ factors when $d_{\mathrm{tot}} = 0$.
- **vs Banker-OMD (Huang et al., 2023) & BOLD (Joulani et al., 2013)**: BOLD runs independent non-delayed copies at the cost of losing $d_{\mathrm{tot}}$ dependence and the $\sqrt{d_{\mathrm{tot}}}$ branch; this paper adapts Banker-OMD's historical-combination principle from delayed multi-armed bandits to second-order excess-loss expert aggregation and Hessian-based ONS updates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First universal OCO algorithm under delayed feedback, with an unusually clean and unified fractional-bookkeeping design across both Delayed ML-Prod and Delay-Accounting ONS.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Pure theory paper with rigorous proofs and thorough bound comparisons, but completely lacks empirical experiments to assess practical constants and runtime.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition of the problem setting, algorithmic invariants, and proof sketches, with Appendix E offering a lucid diagnosis of why delays break standard ML-Prod.
- Value: ⭐⭐⭐⭐⭐ Closes the core open question of curvature adaptation under delayed feedback while simultaneously advancing the state of the art for known-curvature exp-concave delayed OCO.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Discounted Online Convex Optimization: Uniform Regret Across a Continuous Interval](../../ICLR2026/learning_theory/discounted_online_convex_optimization_uniform_regret_across_a_continuous_interva.md)
- [\[ICLR 2027\] Universal interpolation for deep residual self-attention networks](universal_interpolation_for_deep_residual_self-attention_networks.md)
- [\[ICLR 2026\] Lipschitz Bandits with Stochastic Delayed Feedback](../../ICLR2026/learning_theory/lipschitz_bandits_with_stochastic_delayed_feedback.md)
- [\[ICLR 2026\] Online Inventory Optimization in Non-Stationary Environment](../../ICLR2026/learning_theory/online_inventory_optimization_in_non-stationary_environment.md)
- [\[NeurIPS 2025\] Computable Universal Online Learning](../../NeurIPS2025/learning_theory/computable_universal_online_learning.md)

</div>

<!-- RELATED:END -->
