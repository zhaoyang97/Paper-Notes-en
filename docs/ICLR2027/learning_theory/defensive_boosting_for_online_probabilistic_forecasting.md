---
title: >-
  [Paper Note] Defensive Boosting for Online Probabilistic Forecasting
description: >-
  [ICLR 2027][Learning Theory][Online Boosting] A single-learner defensive forecasting algorithm that simultaneously achieves online gradient boosting Brier-span regret and optimal weak-to-strong boosting rates with 20-66x faster per-round runtime.
tags:
  - ICLR 2027
  - Learning Theory
  - Online Boosting
  - Defensive Forecasting
  - Multiaccuracy
  - Probabilistic Forecasting
date: 2026-12-19
content_hash: 31f82078e2ff4b5c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/defensive_boosting_for_online_probabilistic_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/defensive_boosting_for_online_probabilistic_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# Defensive Boosting for Online Probabilistic Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2608.13554](https://arxiv.org/abs/2608.13554)  
**OpenReview**: [https://openreview.net/forum?id=vBwRAh5nc2](https://openreview.net/forum?id=vBwRAh5nc2)  
**Code**: [https://github.com/aaroth/defensive-boosting](https://github.com/aaroth/defensive-boosting)  
**Area**: Learning Theory  
**Keywords**: Online Boosting, Defensive Forecasting, Multiaccuracy, Probabilistic Forecasting, Strongly Adaptive Online Learning  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/defensive_boosting_for_online_probabilistic_forecasting/](https://en.papernotes.org/ICLR2027/learning_theory/defensive_boosting_for_online_probabilistic_forecasting/)  

## TL;DR
This paper introduces the Defensive Booster, a single-learner defensive forecasting algorithm that operationalizes the dual view of boosting to simultaneously achieve online gradient boosting's span Brier-loss guarantee and online weak-to-strong boosting's optimal classification rate, running 20–66× faster per round than 100-learner ensembles.

## Background & Motivation
In adversarial online probabilistic forecasting, a learner observes a context on each round, outputs a probability for a binary outcome, and is evaluated by Brier score (the squared-error proper scoring rule). Given an online learning algorithm for a weak hypothesis class, existing online boosting methods split into two mutually incomparable paradigms. Online gradient boosting, exemplified by OGB (Beygelzimer et al., 2015a), casts boosting as online convex optimization over linear combinations of weak hypotheses and unconditionally competes in Brier score with the best predictor in the norm-bounded span of the weak class on every sequence—yet offers no accuracy guarantee when the span itself lacks an accurate numerical predictor. Online weak-to-strong boosting, including OSBoost (Chen et al., 2012), Online BBM, and AdaBoost.OL (Beygelzimer et al., 2015b), drives classification error to zero at the optimal rate whenever a smooth weak-learning condition holds, but provides little fallback when that condition fails and natively outputs weighted votes rather than calibrated probabilities.

Beneath this theoretical divide lies an architectural and computational bottleneck. Both existing traditions instantiate the primal view of the boosting game by maintaining large ensembles—typically 100 weak learners in parallel—and learning a weighted combination of their predictions. Even a brute-force workaround that runs multiple ensemble boosters in parallel and aggregates their forecasts via exponential weighting under Brier loss pays the cost of 400 weak learners, degrades an $O(\varepsilon)$ Brier bound into only an $O(\sqrt{\varepsilon})$ randomized classification-error bound via Cauchy–Schwarz, and offers no verifiable certificate explaining why error remained high.

This paper takes the opposite route by operationalizing the dual view of boosting through defensive forecasting: instead of constructing an ensemble of weak predictors, the forecaster directly outputs probabilities that prevent two statistical auditors from accumulating gain. **Core idea: combine a single second-order weak-class online learner with two scalar adaptive-gradient states via a constant-time 1D affine root rule to enforce both second-order multiaccuracy and self-orthogonality, unconditionally matching online gradient boosting's span regret while turning persistent errors into an ex-post smooth hard-core witness that yields optimal weak-to-strong boosting rates by contrapositive.**

## Method

### Overall Architecture
The Defensive Booster maps binary outcomes and probability forecasts linearly onto $[-1, 1]$, writing signed labels $\sigma_t = 2Y_t - 1$, signed forecasts $\mu_t = 2p_t - 1$, and residuals $r_t = \sigma_t - \mu_t$. On each round, rather than aggregating an ensemble of weak hypotheses, the algorithm queries one weak-class oracle and two scalar adaptive-gradient states, forms an affine test function of the candidate forecast $\mu$, and outputs its root in $[-1, 1]$ as the forecast. Once the outcome is revealed, scalar residual feedback updates all three primitives in $O(1)$ extra arithmetic, and wrapping each primitive in a second-order dyadic-interval specialist reduction directly extends all guarantees to every contiguous time interval.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context Input & Internal States"] --> B["Dual Auditors & Second-Order Primitives<br/>Single Weak Oracle + Scalar OGD States S / A"]
    B --> C["1D Affine Root-Rule Forecasting<br/>Solve Root of F_t(μ) to Output p_t"]
    C --> D["Observe Outcome & Compute Residual r_t<br/>Update Weak Oracle, S, and A"]
    D --> E["Dual Hard-Core Weights & Unified Guarantees<br/>Unconditional Span Brier Bound + Optimal Weak-to-Strong Rate"]
    B -->|Wrap with Dyadic-Interval Specialists| F["Second-Order Strongly Adaptive Extension<br/>O(log T) Active Copies for Every Interval"]
```

### Key Designs

**1. Dual Auditors & Second-Order Primitives: Self-Bounding Error by Residual Energy**

Achieving the optimal $1/(\gamma^2\varepsilon)$ weak-to-strong sample complexity—rather than a loose $1/(\gamma^2\varepsilon^2)$ rate—requires audit errors to scale with the square root of cumulative squared residuals (the residual energy $S_T = \sum_{t=1}^T r_t^2 = 4\sum_{t=1}^T (Y_t - p_t)^2$) rather than $\sqrt{T}$. The algorithm therefore pairs two complementary orthogonality auditors: a weak-class auditor enforces multiaccuracy by ensuring no hypothesis in the symmetric weak class $\mathcal{H}$ correlates with the forecast residuals, while a self-auditor enforces self-orthogonality by ensuring the forecasts themselves do not correlate with their own residuals. Self-orthogonality is strictly weaker than global online calibration—which cannot be achieved at $O(\sqrt{T})$ rates against adaptive adversaries—yet suffices as the first-order optimality condition for squared loss.

Only the weak-class auditor depends on $\mathcal{H}$, requiring a single black-box online linear learner with a second-order regret bound (such as second-order entropy-FTRL for finite classes or projected adaptive gradient ascent for the Euclidean ball). Both the self-auditor state $\mathsf{S}$ and the auditor-aggregation state $\mathsf{A}$ run identical, class-independent 1D scalar adaptive OGD initialized at $a_1=0, V_0=4$ with updates $a_{t+1}=\Pi_{[-1,1]}(a_t + g_t/\sqrt{V_{t-1}})$ and $V_t = V_{t-1}+g_t^2$, guaranteeing $4\sqrt{\sum g_t^2}+8$ regret with zero tunable parameters.

**2. 1D Affine Root-Rule Forecasting: Eliminating Aggregated Auditor Gain in Constant Time**

Given the weak-class oracle output $\widehat{h}_t \in [-1,1]$, the self-auditor state $\theta_t \in [-1,1]$, and the aggregation state $\lambda_t \in [-1,1]$, the algorithm forms convex weights $q_{H,t}=(1+\lambda_t)/2$ and $q_{S,t}=(1-\lambda_t)/2$ and constructs the affine test function:

$$F_t(\mu) = q_{H,t}\widehat{h}_t + q_{S,t}\theta_t \mu$$

To prevent the aggregated auditor from gaining regardless of how the adversary sets $\sigma_t \in [-1,1]$, the forecaster selects $\mu_t = \operatorname{Root}(F_t)$: any zero of $F_t$ in $[-1,1]$ (explicitly $-q_{H,t}\widehat{h}_t/(q_{S,t}\theta_t)$ when defined and in range), $1$ if $F_t$ is everywhere positive on $[-1,1]$, or $-1$ if everywhere negative. This closed-form rule guarantees $F_t(\mu_t)(\sigma_t - \mu_t) \le 0$ on every round. Because the two endpoint comparators $\lambda = 1$ and $\lambda = -1$ of $\mathsf{A}$ recover the pure weak-class and self auditors respectively, combining this nonpositive-gain condition with the second-order regret bounds of $\mathsf{A}$, $\mathsf{S}$, and the weak oracle directly yields Theorem 3.3's joint certificate:

$$\sup_{h\in\mathcal{H}}\left|\sum_{t=1}^T h(x_t)(\sigma_t-\mu_t)\right| \le A_H\sqrt{S_T}+B_H, \qquad \left|\sum_{t=1}^T \mu_t(\sigma_t-\mu_t)\right| \le A_S\sqrt{S_T}+B_S$$

with $A_H = a_\mathcal{H}+4$, $B_H = b_\mathcal{H}+8$, $A_S = 8$, and $B_S = 16$. The resulting probability $p_t=(1+\mu_t)/2$ is not a linear combination or majority vote of weak learners, yet locks down both correlations at single-learner cost.

**3. Dual Hard-Core Weights & Unified Guarantees: Parallel Consequences of One Certificate**

The two guarantees emerge in parallel from Theorem 3.3 rather than one implying the other. First, expanding squared loss via convexity gives $(\sigma_t-\mu_t)^2 \le (\sigma_t - f(x_t))^2 + 2r_t(f(x_t)-\mu_t)$ for any $f \in \operatorname{span}_\Lambda(\mathcal{H})$. Multiaccuracy bounds the residual correlation with $f$, while self-orthogonality bounds the correlation with $\mu_t$, yielding an unconditional second-order Brier-span regret bound where excess loss scales as $(\Lambda A_H + A_S)\sqrt{B_T/T}$ and automatically accelerates to $O(1/T)$ in the realizable span regime ($B_f=0$).

Second, viewing $p_t$ as a randomized classifier with conditional mistake probability $w_t = |Y_t - p_t| \in [0,1]$, its average density $\rho_w$ equals the randomized classification error and obeys the identity $w_t\sigma_t = (\sigma_t - \mu_t)/2$. Multiaccuracy alone (without self-orthogonality) translates into an upper bound on the weak class's normalized edge under the mistake weighting:

$$\operatorname{edge}_{\mathcal{H}}(w) \le \frac{A_H\sqrt{TB_T} + B_H/2}{T\rho_w}$$

This realizes the dual side of the boosting game: if randomized classification error remains persistently large, $w_t$ automatically forms an ex-post smooth, low-edge hard-core distribution certifying that the weak-learning condition failed on the realized transcript. Conversely, whenever the transcript satisfies the $(\rho_0,\gamma_0)$-smooth weak-learning condition, contradiction forces both $B_T$ and $\rho_w$ below $\max\{\rho_0, 4A_H^2/(\gamma_0^2 T), B_H/(\gamma_0 T)\}$, matching the optimal $\tilde{O}(1/(\gamma_0^2\varepsilon))$ rate of Beygelzimer et al. (2015b), while thresholding at $1/2$ incurs deterministic 0/1 error at most $2\rho_w$. Two separation propositions in Appendix B formally prove that neither guarantee implies the other.

**4. Second-Order Strongly Adaptive Extension: Local Hard-Core Witnesses Across Every Interval**

To handle non-stationary streams and distribution shifts, the paper wraps the weak-class oracle and both scalar OGD routines $\mathsf{S}$ and $\mathsf{A}$ in a canonical dyadic-interval specialist wrapper aggregated via second-order confidence-rated experts (Adapt-ML-Prod), feeding the aggregated outputs into the same 1D root rule. Preserving second-order dependence on local residual energy $S_I = \sum_{t\in I} r_t^2$ is crucial—standard $O(\sqrt{|I|})$ interval regret would degrade the weak-to-strong rate to $1/(\gamma_0^2\varepsilon^2)$. Maintaining at most $1+\lceil\log_2 T\rceil$ active copies per round, a single forecast sequence simultaneously achieves both interval span-regret and interval weak-to-strong bounds on every contiguous interval $I \subseteq [T]$, producing localized hard-core witnesses that pinpoint when weak learnability fails without any explicit change-point detector.

### Loss & Training
Rather than minimizing a surrogate loss over ensemble weights, the algorithm drives its online linear primitives directly with residual-derived gains: $c_t = r_t \in [-2,2]$ for the weak-class oracle, $u_t = \mu_t r_t$ for $\mathsf{S}$, and $v_t = (z_{H,t}-z_{S,t})/2$ for $\mathsf{A}$. All hyperparameters are fixed globally across all experiments without per-stream tuning: both scalar states use $V_0=4$; finite classes use second-order entropy-FTRL over their symmetric closure, and Euclidean unit-ball classes use projected adaptive gradient ascent with step $0.5/\sqrt{4+\sum \|c_s x_s\|_2^2}$. Per-round complexity is $C_H + O(1)$, compared to $NC_H + O(N)$ for $N=100$ ensemble baselines. Because the root sign lemma holds for any $\sigma_t \in [-1,1]$, the exact same algorithm extends untouched to bounded real-valued regression $Y_t \in [0,1]$ with the identical squared-loss span guarantee.

## Key Experimental Results

### Main Results
On four naturally ordered real binary streams evaluated in single-pass chronological order without shuffling (using 128-dimensional deterministic signed feature hashing and the Euclidean unit-ball weak class), the Defensive Booster is compared against 100-learner ensembles (OGB, Online BBM, AdaBoost.OL, OSBoost), a 400-learner Brier-loss aggregator, and unboosted single-learner controls (combining Table 1 and Appendix Table 5):

| Dataset (Rounds) | Metric | Defensive (1) | Adaptive Def. (16-20) | Unboosted reg. (1) | OGB (100) | BBM (100) | AdaBoost.OL (100) | OSBoost (100) | Brier agg. (400) |
|---|---|---|---|---|---|---|---|---|---|
| Bank (41,188) | Brier loss | 0.0800 | 0.0807 | 0.0845 | 0.0791 | 0.1026 | 0.1046 | 0.1679 | **0.0790** |
| Electricity (45,312) | Brier loss | 0.0772 | **0.0644** | 0.1957 | 0.1516 | 0.2010 | 0.1007 | 0.1167 | 0.1006 |
| Airlines (539,383) | Brier loss | 0.2094 | **0.2066** | 0.2190 | 0.2094 | 0.3411 | 0.3417 | 0.2354 | 0.2094 |
| Occupancy (20,560) | Brier loss | 0.0071 | **0.0069** | 0.0396 | 0.0159 | 0.0138 | 0.0103 | 0.0406 | 0.0101 |
| Real-stream runtime | μs / round | **14–16** | 85–89 | 9–11 | 803–838 | 288–352 | 522–543 | 349–382 | 1981–2082 |

To isolate the separation and unification of the two theoretical guarantees, two controlled synthetic streams ($T=3000$, mean over 20 seeds, Table 3) are evaluated: `Binary aggregation` satisfies the smooth weak-learning condition with edge 0.16 while imposing a 0.0860 Brier floor on every fixed affine span score; `Random-label mixture` replaces 35% of labels with random bits to break weak learnability while retaining an informative linear span (offline least-squares span loss 0.1847).

| Synthetic Stream | Metric | Defensive (1) | Unboosted reg. (1) | OGB (100) | BBM (100) | AdaBoost.OL (100) | OSBoost (100) | Brier agg. (400) |
|---|---|---|---|---|---|---|---|---|
| Binary aggregation | 0/1 error | 0.0026 | 0.1026 | 0.0331 | 0.0041 | 0.0042 | 0.0068 | **0.0025** |
| Binary aggregation | Brier loss | **0.0018** | 0.0944 | 0.0338 | 0.0041 | 0.0033 | 0.0192 | 0.0025 |
| Binary aggregation | Rand. err. | **0.0036** | 0.2124 | 0.0935 | 0.0041 | 0.0052 | 0.0713 | 0.0099 |
| Random-label mixture | Brier loss | 0.1965 | 0.2158 | **0.1933** | 0.2963 | 0.2708 | 0.2467 | 0.1937 |

### Ablation Study
Further evaluations isolate the strongly adaptive variant across five controlled distribution-shift patterns on the INSECTS optical-sensor benchmark (Appendix Table 7) and test the unmodified bounded-outcome regression extension against 100-stage OGB on three chronological regression datasets (Appendix Table 6):

| Scenario / Dataset | Rounds | Metric | Basic / Defensive (1) | Adaptive / OGB (100) | Note |
|---|---|---|---|---|---|
| INSECTS - Abrupt | 52,848 | Brier / 0/1 | 0.1307 / 0.1905 | **0.1198 / 0.1697** | Adaptive variant sharply cuts post-shift spikes |
| INSECTS - Incremental-gradual | 24,150 | Brier / 0/1 | 0.0905 / 0.1321 | **0.0877 / 0.1235** | Adaptive improves both Brier and 0/1 error |
| INSECTS - Inc.-abrupt recurring | 79,986 | Brier / 0/1 | 0.0871 / 0.1231 | **0.0813 / 0.1148** | Consistent gains under recurring abrupt shifts |
| INSECTS - Inc. recurring | 79,986 | Brier / 0/1 | 0.0829 / 0.1151 | **0.0769 / 0.1064** | Lower error across recurring incremental drift |
| INSECTS - Incremental | 57,018 | Brier / 0/1 | **0.1700 / 0.2535** | 0.1711 / 0.2547 | Essentially tied under continuous drift (diff $\le 0.0012$) |
| Reg.: Appliance Energy | 17,762 | Norm. MSE / RMSE | **0.0013443 / 73.330** | 0.0016461 / 81.145 | 18% lower MSE than 100-stage OGB; 64.7× faster |
| Reg.: Bike Demand | 15,642 | Norm. MSE / RMSE | **0.0013440 / 73.322** | 0.0018824 / 86.773 | 29% lower MSE than 100-stage OGB; 65.9× faster |
| Reg.: Interstate Traffic | 36,518 | Norm. MSE / RMSE | **0.0038040 / 616.769** | 0.0045762 / 676.473 | 17% lower MSE than 100-stage OGB; 69.6× faster |

### Key Findings
- **Tracking the stronger regime without ensemble overhead**: On `Binary aggregation`, the Defensive Booster achieves lower Brier loss (0.0018) and randomized error (0.0036) than every 100-learner ensemble and the 400-learner aggregator (0.0025), while on `Random-label mixture` it closely tracks OGB (0.1965 vs. 0.1933) and vastly outperforms classification boosters. On Electricity and Occupancy, it cuts Brier loss by 61% and 82% relative to unboosted regression, confirming that gains stem from defensive aggregation rather than simply using fewer learners.
- **Orders-of-magnitude speedup and hyperparameter robustness**: Maintaining a single weak learner makes the basic Defensive Booster 20–66× faster per round than 100-learner ensembles (130–150× faster than the Brier aggregator) on binary streams and 65–70× faster than OGB on regression streams; even the strongly adaptive variant (16–20 active copies) remains 3–10× faster than 100-learner ensembles. Across a 16× one-at-a-time sweep of baseline learning rates, stage steps, and target-edge parameters on Electricity and Occupancy, the parameter-free Defensive Booster retains the lowest Brier loss at every tested setting.
- **Empirical confirmation of hard-core witnesses**: Diagnostic trajectories on `Random-label mixture` and the abrupt INSECTS stream verify that while randomized error density stays bounded away from zero due to random labels or drift, the weak-class edge under the mistake weights steadily decays, directly instantiating Theorem 4.4 and Corollary 5.3.

## Highlights & Insights
- **Sidestepping online calibration lower bounds via self-orthogonality**: Adversarial sequential calibration cannot be obtained at $O(\sqrt{T})$ rates, yet squared-loss span optimality only requires a single scalar self-orthogonality constraint. Enforcing it with one parameter-free scalar OGD state adds zero asymptotic rate penalty and can be reused for other squared-loss or generalized linear online prediction problems.
- **Operationalizing the dual boosting game with an exact 1D root**: Rather than maintaining an explicit 100-learner weighted vote, the Defensive Booster specializes the variational-inequality framework of Farina and Perdomo (2026) into a closed-form affine root solve, trading ensemble maintenance for auditor neutralization with both theoretical optimality and minimal implementation footprint.
- **Forecast errors as built-in diagnostic certificates**: Because the mistake weights $|Y_t - p_t|$ naturally form a smooth hard-core witness without storing past distributions, pairing the algorithm with dyadic-interval specialists yields an out-of-the-box tool for localizing concept drift and diagnosing where a feature representation loses predictive edge.

## Limitations & Future Work
- **Stronger weak-oracle requirement**: Unlike the weak-online-learning model of Beygelzimer et al. (2015b), which only assumes a weak learner attains positive classification edge on weighted streams, this reduction requires a second-order no-regret linear-loss oracle over $\mathcal{H}$. Extending the framework to complex nonlinear weak classes (such as incremental decision trees) where exact second-order linear oracles are unavailable requires approximate surrogates.
- **Metric trade-offs on non-stationary binary streams and scope**: On Electricity, the basic Defensive Booster dominates in Brier loss but trails AdaBoost.OL slightly in deterministic 0/1 error (0.108 vs. 0.102) until strong adaptivity is enabled (0.085). Moreover, the current formulation targets binary probabilities and bounded scalar regression, leaving multiclass simplex forecasting under log loss or Brier loss open.
- **Concrete next steps**: Generalizing the 1D affine root rule to low-dimensional variational-inequality or fixed-point solvers over the probability simplex would unlock multiclass defensive boosting, and studying approximate second-order oracles could broaden compatibility with tree-based or neural weak learners.

## Related Work & Insights
- **vs OGB (Beygelzimer et al., 2015a)**: OGB chains $N$ weak learners to perform functional online gradient descent with unconditional span regret but no weak-to-strong classification guarantee; under the same linear-loss oracle primitive, the Defensive Booster uses one learner to match the second-order span rate while adding optimal weak-to-strong boosting and achieving 20–70× speedups.
- **vs Online BBM / AdaBoost.OL / OSBoost (Beygelzimer et al., 2015b; Chen et al., 2012)**: These primal-view algorithms maintain $N$ parallel weak classifiers to drive classification error to zero under weak learnability, but offer weak fallbacks and poorly calibrated probabilities when the assumption fails; the Defensive Booster works on the dual side to match the optimal $\tilde{O}(1/(\gamma^2\varepsilon))$ rate while falling back gracefully to span competition with hard-core certificates.
- **vs Defensive Forecasting & Multicalibration (Vovk et al., 2005b; Farina & Perdomo, 2026; Kearns et al., 2025)**: This paper instantiates Farina and Perdomo's variational-inequality reduction as a deterministic 1D root rule—the first online boosting theorem derived this way—and replaces costly multicalibration with multiaccuracy plus self-orthogonality to achieve both tight rates and practical efficiency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies two provably incomparable online boosting paradigms through a single-learner, dual-view defensive forecasting algorithm with an exact 1D affine root rule.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validates both regimes via separation-engineered synthetic streams, four chronological real binary streams, three regression streams, five INSECTS drift benchmarks, and parameter-sensitivity sweeps.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clean proofs, formal separation propositions, and transparent empirical diagnostics make the paper a pleasure to read.
- Value: ⭐⭐⭐⭐⭐ Delivers both a foundational learning-theory result and a practically appealing, tuning-free, open-source algorithm with $O(1)$ per-round overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Boosting for Predictive Sufficiency](../../ICLR2026/learning_theory/boosting_for_predictive_sufficiency.md)
- [\[ICLR 2027\] Universal Online Convex Optimization With Delayed Feedback](universal_online_convex_optimization_with_delayed_feedback.md)
- [\[NeurIPS 2025\] Revisiting Agnostic Boosting](../../NeurIPS2025/learning_theory/revisiting_agnostic_boosting.md)
- [\[ICLR 2026\] Robustness of Probabilistic Models to Low-Quality Data: A Multi-Perspective Analysis](../../ICLR2026/learning_theory/robustness_of_probabilistic_models_to_low-quality_data_a_multi-perspective_analy.md)
- [\[ICLR 2026\] Online Decision-Focused Learning](../../ICLR2026/learning_theory/online_decision-focused_learning.md)

</div>

<!-- RELATED:END -->
