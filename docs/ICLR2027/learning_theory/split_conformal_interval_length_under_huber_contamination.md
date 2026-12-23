---
title: >-
  [Paper Note] Split Conformal Interval Length under Huber Contamination
description: >-
  [ICLR 2027][Learning Theory][Conformal Prediction] Establishes uniform finite-sample upper bounds, matching minimax lower bounds, and exact worst-case breakdown thresholds for split conformal prediction interval length under joint training and calibration Huber contamination.
tags:
  - ICLR 2027
  - Learning Theory
  - Conformal Prediction
  - Huber Contamination
  - Interval Length
  - Minimax Lower Bound
date: 2026-12-19
content_hash: fd7d5b7b742ccd21
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/) for clean math rendering, diagrams, and cross-venue search.

# Split Conformal Interval Length under Huber Contamination

**Conference**: ICLR 2027  
**arXiv**: [2610.15458](https://arxiv.org/abs/2610.15458)  
**OpenReview**: [https://openreview.net/forum?id=CZAYiyPA34](https://openreview.net/forum?id=CZAYiyPA34)  
**Area**: Learning Theory  
**Keywords**: split conformal prediction, Huber contamination, prediction interval length, minimax lower bound, robust uncertainty quantification  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/](https://en.papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/)  

## TL;DR
This paper derives distribution-uniform finite-sample upper bounds and matching minimax lower bounds for the interval-length deviation of split conformal prediction (SCP) from its clean population oracle under joint training and calibration Huber contamination, characterizes the exact worst-case calibration breakdown at $\delta_2 = \alpha$, and extends the guarantees to CQR and adaptive residual scores.

## Background & Motivation
Split conformal prediction (SCP) delivers distribution-free, finite-sample marginal coverage guarantees for black-box regression models by fitting a predictor on a training split and computing an empirical nonconformity-score quantile on a held-out calibration split. In regression, the informativeness (efficiency) of a conformal predictor is measured by prediction-interval length, where shorter intervals at the target coverage $1-\alpha$ are preferred. However, existing theoretical analyses of conformal interval length (such as Lei et al., 2018; Sesia & Candes, 2020) largely assume clean exchangeable data, whereas robustness studies under contamination or nonexchangeability (such as Barber et al., 2023) focus primarily on coverage degradation or modified conformal procedures rather than interval-length efficiency.

The central challenge is that training-stage contamination and calibration-stage contamination perturb interval length through fundamentally different mechanisms: training contamination (level $\delta_1$, distribution $Q_1$) perturbs the fitted predictor and thereby shifts all calibration scores, whereas calibration contamination (level $\delta_2$, distribution $Q_2$) directly alters the score mixture distribution and shifts its empirical quantile. The closest prior calibration-contamination analysis (Clarkson et al., 2024) bounds expected order-statistic differences using the 1-Wasserstein distance between clean and contaminating score distributions multiplied by a $\Theta(\sqrt{n_2})$ factor—an upper bound that can become vacuous when $Q_2$ is arbitrary and unbounded, and that fails to separate vanishing finite-sample fluctuation from non-vanishing population bias.

This paper aims to quantify how joint Huber contamination distorts the interval length of unmodified SCP relative to the clean population oracle without restricting the contaminating distributions $Q_1, Q_2$. **Core idea: decompose the quantile error into four stage-specific components (training contamination, training sampling, calibration sampling, and calibration contamination), bound them uniformly over arbitrary $(Q_1, Q_2)$ via uniform replacement stability and local clean score-density regularity, and prove sharpness through a minimax lower bound on an asymmetric location submodel alongside an exact worst-case calibration analysis.**

## Method

### Overall Architecture
Given a clean distribution $P_0$ and target miscoverage $\alpha \in (0, 1/2)$, the training sample $\mathcal{D}_1 \sim P_1^{n_1}$ and calibration sample $\mathcal{D}_2 \sim P_2^{n_2}$ are drawn from Huber mixtures $P_1 = (1-\delta_1)P_0 + \delta_1 Q_1$ and $P_2 = (1-\delta_2)P_0 + \delta_2 Q_2$. The analysis proceeds along four tightly linked components: a four-term finite-sample upper bound under joint contamination, a local minimax lower bound verifying rate sharpness, an exact worst-case calibration breakdown and coverage-correction analysis, and extensions to set-level discrepancy as well as CQR and adaptive residual scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Joint Training & Calibration<br/>Huber-Contaminated Samples"] --> B["Four-Term Quantile Decomposition<br/>& Uniform Upper Bound"]
    B --> C["Minimax Lower Bound<br/>on Location Submodel"]
    B --> D["Exact Worst-Case Calibration<br/>& Nominal-Level Correction"]
    B --> E["Alternative Scores &<br/>Set-Level Discrepancy"]
    C --> F["Local Rate Sharpness"]
    D --> G["Breakdown Threshold & Coverage"]
    E --> H["CQR & Adaptive Length Bounds"]
```

### Key Designs

**1. Four-Term Quantile Decomposition & Uniform Upper Bound: decouple training and calibration mechanisms without restricting $(Q_1, Q_2)$**

To separate finite-sample fluctuation from persistent contamination bias under arbitrary contaminating distributions, the authors couple a clean training set $\mathcal{D}_0 \sim P_0^{n_1}$ and a contaminated training set $\mathcal{D}_1 \sim P_1^{n_1}$ via independent Bernoulli replacements so that they differ in at most $K \sim \mathrm{Binomial}(n_1, \delta_1)$ observations. The calibration-quantile deviation $|\widehat{q}(\mathcal{D}_1; \mathcal{D}_2) - q(P_0; P_0)|$ is then split into four terms: training contamination error $|\widehat{q}(\mathcal{D}_1; \mathcal{D}_2) - \widehat{q}(\mathcal{D}_0; \mathcal{D}_2)|$, clean training sampling error $|\widehat{q}(\mathcal{D}_0; \mathcal{D}_2) - \widehat{q}(P_0; \mathcal{D}_2)|$, calibration sampling error $|\widehat{q}(P_0; \mathcal{D}_2) - q(P_0; P_2)|$, and calibration contamination bias $|q(P_0; P_2) - q(P_0; P_0)|$.

On the training side, the paper introduces $L$-uniform replacement stability (Definition 4.1): changing at most $k$ training observations alters the fitted predictor in supremum norm by at most $Lk/n_1$ (explicitly verified for $\ell_2$-regularized linear quantile regression with $L = 2B_x^2\max\{\tau, 1-\tau\}/\lambda$, without requiring bounded responses). Combining Hoeffding's inequality on $K/n_1$ with 1-Lipschitz perturbation of order statistics yields a uniform $L(\delta_1 + \sqrt{\log n_1 / n_1})$ bound, while clean training sampling error is controlled by sampling stability $\eta_{n_1}(P_0)$. On the calibration side, the mixture identity $F_{P_0, P_2}(t) = (1-\delta_2)F_{P_0, P_0}(t) + \delta_2 F_{P_0, Q_2}(t)$ sandwiches $q(P_0; P_2)$ between $q_-(\delta_2)$ and $q_+(\delta_2)$ for every $Q_2$. Under a local clean score-density lower bound $r_0 > 0$ and the DKW inequality, Theorem 4.1 establishes the joint interval-length deviation bound:

$$2\bigl|\widehat{q}(\mathcal{D}_1;\mathcal{D}_2)-q(P_0;P_0)\bigr| \le 2\eta_{n_1}(P_0) + 2L\left(\delta_1+\sqrt{\frac{\log n_1}{n_1}}\right) + \frac{2}{(1-\delta_2)r_0}\left(\sqrt{\frac{\log(2/\gamma)}{2n_2}}+\frac{2}{n_2}+\delta_2(1-\alpha)\right)$$

Unlike Wasserstein-based bounds that can diverge under unbounded outliers and carry $\Theta(\sqrt{n_2})$ factors, this bound holds uniformly over all $(Q_1, Q_2)$ and cleanly separates vanishing $O(n_1^{-1/2}, n_2^{-1/2})$ sampling errors from non-vanishing $O(L\delta_1 + \delta_2/((1-\delta_2)r_0))$ contamination terms.

**2. Minimax Lower Bound on Location Submodel: verify structural tightness of all four rate components**

To test whether any term in the upper bound is an artifact of loose analysis, the paper studies an intercept-only regular asymmetric location submodel $X=0, Y=\theta+\varepsilon$ ($\theta \in [-h_0/2, h_0/2]$) whose noise density $g$ satisfies local KL/TV bounds and asymmetry $q_g'(0) \neq 0$, ensuring that location estimation error translates linearly into quantile deviation. Because an unbounded $Q_2$ makes expected interval-length loss infinite via the $\delta_2^{n_2}$ event where all calibration points are contaminated, the lower bound is formulated under a fixed-probability minimax tail criterion over all measurable (possibly randomized) predictors $\widehat{\theta}(\mathcal{D}_1) \in \Theta$.

The proof constructs four least-favorable mechanisms: Le Cam two-point KL indistinguishability gives $\Omega(L_\star n_1^{-1/2})$ for clean training; Huber-neighborhood overlap whenever $\mathrm{TV}(P_{\theta_-}, P_{\theta_+}) \le \delta_1/(1-\delta_1)$ gives $\Omega(L_\star \delta_1)$ for training contamination; uniform Beta anti-concentration of the conformal rank yields $\Omega(n_2^{-1/2}/r_\star)$ for calibration sampling; and coupling low- and high-score point-mass contaminations yields $\Omega(\delta_2/r_\star)$ for calibration contamination. Combining these yields Theorem 4.2 / B.1:

$$\Omega\!\left(L_\star\bigl(n_1^{-1/2}+\delta_1\bigr)+\frac{n_2^{-1/2}+\delta_2}{r_\star}\right)$$

Appendix B.9 further constructs a bounded $\tanh(y/\sigma)$ M-estimator on this submodel that attains the matching fixed-confidence upper rate, establishing local sharpness up to constant factors within the standard absolute-residual SCP architecture.

**3. Exact Worst-Case Calibration & Nominal-Level Correction: pinpoint the breakdown threshold $\alpha$ and sharpness of multiplicative coverage correction**

While the density-based upper bound explains sensitivity via $r_0^{-1}$, it does not capture the exact boundary behavior as $\delta_2$ approaches $\alpha$. Proposition 4.1 evaluates $\mathfrak{D}_\alpha(\delta_2) := \sup_{Q_2} 2|q(P_0; P_2) - q(P_0; P_0)|$ in closed form: for $0 \le \delta_2 < \alpha$, the exact worst-case deviation is $2\max\{q_+(\delta_2) - q(P_0; P_0),\, q(P_0; P_0) - q_-(\delta_2)\}$, with maximal contraction attained by a zero-score point mass ($M=0$) and maximal inflation attained by any point mass $M > q_+(\delta_2)$. For $\delta_2 \ge \alpha$, sending $M \to \infty$ drives maximal inflation to $+\infty$ while contraction remains bounded, proving that $\alpha$ is the exact breakdown threshold and that breakdown is strictly inflation-driven.

Turning to clean-distribution coverage under low-score calibration contamination, Barber et al. (2023) established the multiplicative nominal-level correction $\alpha'_{\mathrm{tight}} = \alpha(1-\delta_2)$ guaranteeing $\mathrm{Coverage}_{P_0}(\alpha'_{\mathrm{tight}}) \ge 1-\alpha$. Proposition 4.2 proves that this correction is asymptotically sharp: for any $\alpha' > \alpha(1-\delta_2)$, a standard Gaussian clean model with a zero-point-mass contaminant satisfies $\mathrm{Coverage}_{P_2}(\alpha') \ge 1-\alpha'$ while strictly violating $\mathrm{Coverage}_{P_0}(\alpha') < 1-\alpha$ for all sufficiently large $n_2$.

**4. Alternative Scores & Set-Level Discrepancy: extend bounds to interval center shifts, CQR, and adaptive residuals**

Interval length alone does not capture center displacement of the prediction set. Corollary 4.1 bounds the Lebesgue measure of the symmetric difference $\sup_x \mathrm{Leb}(C_{\mathrm{cont}}(x) \triangle C_{\mathrm{clean}}(x))$ by combining the predictor supremum-norm perturbation with the length bound on the same training event, adding zero extra failure probability (simply doubling the training-side constants from 2 to 4).

The decomposition also extends to heteroscedastic nonconformity scores (Remark 4.1 and Appendix B.6). For CQR ($R^{\mathrm{CQR}} = \max\{\ell(x)-y, y-u(x)\}$), 1-Lipschitzness of the max operator under componentwise replacement stability yields an additive interval-length bound $4\varepsilon_{\mathrm{train}}^{\mathrm{CQR}} + 2\varepsilon_{\mathrm{cal}}^{\mathrm{CQR}}$. For adaptive residuals ($R^{\mathrm{Adaptive}} = |y-\mu(x)|/\sigma(x)$), arbitrary calibration outliers preclude a uniform additive score perturbation bound; under a global positive scale floor $\sigma \ge \underline{\sigma} > 0$, Lemma B.2 instead uses a **multiplicative-additive order-statistic comparison** that ties perturbation directly to the target quantile $q_{\mathrm{Adaptive}}(P_0; P_0)$ rather than the largest residual, preserving distribution uniformity over $Q_2$.

## Key Experimental Results

### Main Results
The authors evaluate training and calibration contamination on a synthetic regression model ($d=5$, 36 fixed basis features with $\ell_2$-regularized quantile regression, $n_1=n_2=5000$, $n_{\mathrm{test}}=10000$, $\alpha=0.1$, 20 repetitions) and four LIBSVM real-world datasets (Abalone, California Housing, CPU Small, YearPredictionMSD, using 3-layer ReLU MLPs). The table below summarizes mean clean-test coverage under low-score calibration contamination using the multiplicative correction $\alpha' = \alpha(1-\delta_2)$ across all 191 contamination levels ($\delta_2 \in [0, 0.95]$) and all three scores (Appendix C.5 and Table 5):

| Dataset | Dim $d$ | Cal. Size $n_{\mathrm{cal}}$ | Mean Coverage Range under $\alpha(1-\delta_2)$ | Note (target $0.90$) |
|---------|---------|--------------------------------|-----------------------------------------------|----------------------|
| Synthetic ($\sigma=3$) | 5 | 5,000 | 0.897 – 0.904 | Tracks 0.90 closely across full grid |
| Abalone | 8 | 1,670 | 0.916 – 0.934 | Above 0.90 everywhere |
| California Housing | 8 | 8,256 | 0.888 – 0.899 | Close to 0.90 with minor finite-sample dip |
| CPU Small | 12 | 3,276 | 0.886 – 0.908 | Stable around 0.90 |
| YearPredictionMSD | 90 | 5,000 | 0.887 – 0.897 | Stable near 0.90 in higher dimension |

### Ablation Study
Controlled comparisons across contamination stages, structured contamination families, correction rules, and replacement schemes (Section 5 and Appendices C–E) isolate each theoretical mechanism:

| Config | Key Metric / Behavior | Note |
|--------|-----------------------|------|
| Training-only ($Q_1 = \mathrm{Dirac}(x^\star, -80)$) | Fitted predictor perturbation slope $56.37 \pm 5.28$ | Length deviation grows roughly linearly with $\delta_1$, no breakdown at $\alpha$ |
| Calibration-only (same point mass $Q_2$) | Steep surge as $\delta_2 \uparrow \alpha = 0.1$ | Diagnostic density minimum $\widehat{r}_0(\delta_2)$ drops monotonically, confirming $r_0^{-1}$ amplification and breakdown at $\alpha$ |
| Joint contamination $(\delta_1, \delta_2)$ | Compounded stage effects | Increasing $\delta_1$ shifts baseline deviation upward across all $\delta_2$, while $\delta_2$ governs steepness near $\alpha$ |
| Multiplicative $\alpha(1-\delta_2)$ vs. Additive $\alpha-\delta_2$ | Additive length diverges to $+\infty$ at $\delta_2 = 0.1$ | Multiplicative rule stays finite and near 0.90 coverage up to $\delta_2 = 0.95$; additive rule is undefined beyond $\alpha$ |
| Bernoulli vs. Fixed-fraction ($k=\lfloor n\delta \rfloor$) | Fixed-fraction removes early surge below $\delta_2 = \alpha$ | Matches Appendix E theory: removes random replacement-count fluctuation while keeping identical asymptotic contamination terms |

### Key Findings
- **Sharp asymmetry between training and calibration sensitivity**: Training contamination induces steady, roughly linear length deviation governed by algorithmic stability $L$, whereas calibration contamination triggers sharp nonlinear inflation via $1/((1-\delta_2)r_0)$ as $\delta_2$ approaches $\alpha$.
- **Score-dependent and family-dependent behavior**: Under synthetic covariate shift plus heteroscedastic noise, Adaptive scores exhibit much smaller maximum mean length changes than Absolute and CQR. Across all four real datasets and all three scores, mean shift produces the largest length deviation among the four structured contamination families, yet structured contaminations remain well below the finite score-200 Dirac reference over most of the pre-breakdown regime.
- **Practical advantage of multiplicative nominal-level correction**: Under adversarial low-score calibration contamination, $\alpha(1-\delta_2)$ avoids both the severe under-coverage of uncorrected calibration and the infinite-length degeneracy of the naive additive rule $\alpha - \delta_2$.

## Highlights & Insights
- **Distribution-uniform decomposition without outlier moment assumptions**: Coupling $\mathcal{D}_0$ and $\mathcal{D}_1$ via Bernoulli replacement and sandwiching the calibration mixture CDF completely removes dependence on the tail behavior of $(Q_1, Q_2)$, overcoming the unbounded Wasserstein bottleneck of earlier analyses.
- **Multiplicative-additive order-statistic comparison for adaptive scores**: Rather than attempting an impossible uniform additive bound on $|y-\mu(x)|/\sigma(x)$ under arbitrary outliers, Lemma B.2 bounds the empirical quantile via $(1+\kappa)\widehat{q}_{\mathrm{clean}} + \beta$, anchoring the error to the clean target quantile instead of the maximum residual—a clean technique reusable for other scale-normalized conformal procedures.
- **Tail-probability minimax formulation**: Recognizing that unbounded calibration contamination makes expected interval-length loss infinite with probability $\delta_2^{n_2}$, the paper adopts a fixed-probability minimax criterion that properly aligns lower bounds with high-probability finite-sample upper bounds.

## Limitations & Future Work
- **Scope restricted to unmodified split conformal regression**: The theory does not cover cross-conformal aggregation, full conformal prediction, or recent conformal procedures that explicitly optimize interval length or multivariate set volume.
- **Gap between stability assumptions and deep neural networks**: While $L$-uniform replacement stability is proved for $\ell_2$-regularized linear quantile regression and a bounded $\tanh$ location estimator, the real-data MLP models do not come with explicit stability constants, and the local clean score density $r_0$ is generally unknown in practice.
- **Conservatism of worst-case bounds on structured shifts**: The minimax lower bound applies to a fixed 1D asymmetric location submodel with submodel-dependent constants, and real-world structured contaminations stay noticeably below the worst-case Dirac reference; tightening bounds under structured contamination classes and analyzing contamination-robust length-optimized conformal predictors remain open directions.

## Related Work & Insights
- **vs Lei et al. (2018)**: Lei et al. analyze finite-sample interval-length convergence of split conformal regression on clean data; this paper generalizes their decomposition to joint training and calibration Huber contamination, recovering their clean setting at $\delta_1 = \delta_2 = 0$.
- **vs Clarkson et al. (2024)**: Clarkson et al. bound expected calibration order-statistic shifts via $\delta_2 C(n_2, k_{n_2}) W_1(\Pi_{P_0}, \Pi_{Q_2})$ with $C = \Theta(\sqrt{n_2})$, which can diverge for unbounded $Q_2$; this paper provides a high-probability bound uniform over $Q_2$ that separates vanishing $O(n_2^{-1/2})$ sampling error from $O(\delta_2/((1-\delta_2)r_0))$ contamination bias.
- **vs Barber et al. (2023)**: Barber et al. derive the multiplicative clean-coverage correction $\alpha' = \alpha(1-\delta_2)$ under Huber calibration contamination; this paper proves its asymptotic sharpness (Proposition 4.2) and complements coverage robustness with a full theory of interval-length efficiency and breakdown.
- **vs Yang et al. (2026, EnCP)**: EnCP modifies conformal prediction via partition-and-vote ensembles to defend against bounded poisoning; this paper characterizes the intrinsic efficiency limits of standard unmodified SCP under arbitrary distributional contamination.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic characterization of split conformal interval-length deviation under joint Huber contamination with uniform upper bounds, matching minimax lower bounds, and exact breakdown thresholds.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly validates three scores, four structured contamination families, coverage corrections, and fixed-fraction replacement across synthetic and four real datasets, though main results rely primarily on plots rather than summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp notation, transparent assumptions and scope caveats, and well-organized proofs across main text and appendices.
- Value: ⭐⭐⭐⭐☆ Provides a clear theoretical benchmark for diagnosing efficiency degradation and breakdown risk when deploying conformal prediction on contaminated regression data.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Singleton-Optimized Conformal Prediction](../../ICLR2026/learning_theory/singleton-optimized_conformal_prediction.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2026\] Quantitative Bounds for Length Generalization in Transformers](../../ICLR2026/learning_theory/quantitative_bounds_for_length_generalization_in_transformers.md)
- [\[ICLR 2026\] Multi-Condition Conformal Selection](../../ICLR2026/learning_theory/multi-condition_conformal_selection.md)

</div>

<!-- RELATED:END -->
