---
title: >-
  [Paper Note] Prediction-Powered Active Testing
description: >-
  [NeurIPS 2026][Learning Theory][Active Testing] Prediction-Powered Active Testing (PPAT) integrates prediction-powered control variates into the unbiased LURE framework to reduce evaluation variance and construct asymptotically valid confidence intervals.
tags:
  - NeurIPS 2026
  - "Learning Theory"
  - Active Testing
  - Prediction-Powered Inference
  - Control Variates
date: 2026-10-30
content_hash: b871239c4a01e523
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/prediction-powered_active_testing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/prediction-powered_active_testing/) for clean math rendering, diagrams, and cross-venue search.

# Prediction-Powered Active Testing

**Conference**: NeurIPS 2026  
**arXiv**: [2607.08347](https://arxiv.org/abs/2607.08347)  
**OpenReview**: [https://openreview.net/forum?id=7YBe8ZysCG](https://openreview.net/forum?id=7YBe8ZysCG)  
**Area**: Learning Theory  
**Keywords**: Active Testing, Prediction-Powered Inference, Control Variates, Risk Estimation, Confidence Intervals  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/prediction-powered_active_testing/](https://en.papernotes.org/NeurIPS2026/learning_theory/prediction-powered_active_testing/)  

## TL;DR
This paper introduces Prediction-Powered Active Testing (PPAT), a label-efficient evaluation framework that combines the unbiased LURE estimator with cheap black-box control variates to residualise the loss and reduce sampling variance, while establishing the first asymptotically valid confidence intervals for active testing.

## Background & Motivation
Rigorous model evaluation is a cornerstone of reliable machine learning deployment. However, in practical evaluation pipelines, collecting massive unlabelled test pools is often straightforward, while acquiring high-quality ground-truth annotations remains prohibitively expensive. Active testing addresses this fundamental bottleneck by adaptively selecting which test points to label via importance sampling, systematically correcting for sampling bias to achieve unbiased risk estimation over the entire test pool. Classic unbiased estimators such as LURE eliminate bias under non-i.i.d. sampling without replacement, but their variance depends heavily on how accurately a learned surrogate model tracks the test loss distribution. When the surrogate is misspecified, importance weights can fluctuate wildly, inflating the estimator's variance. Conversely, interpolation-based methods like Active Surrogate Estimators (ASE) directly impute test losses across the pool using the surrogate; while achieving low variance under tiny labelling budgets, they forfeit finite-sample unbiasedness and suffer from persistent estimation bias.

In modern deep learning ecosystems, practitioners increasingly have access to powerful off-the-shelf black-box predictors (such as TabPFN foundation models or zero-shot CLIP classifiers) that can generate cheap predictions across the entire unlabelled test pool at zero marginal labelling cost. However, directly treating these black-box predictions as pseudo-labels introduces persistent bias that dominates the estimation error as the labelling budget grows; at the same time, existing active testing estimators fail to exploit these informative proxy predictions to curb estimation variance. This tension raises a pivotal question: how can we harness the predictive power of cheap black-box models to shrink evaluation variance without sacrificing the finite-sample unbiasedness of active testing?

This paper resolves the tension by introducing prediction-powered control variates into sampling without replacement. Rather than adopting proxy predictions as biased surrogate targets, the proposed approach centres the proxy loss across the unlabelled pool to construct a zero-mean control variate that residualises the ground-truth loss. **Core idea: combine the unbiased LURE weighting scheme with a prediction-powered control variate into the PPAT estimator, using cheap black-box predictions to residualise the test loss, while deriving matched second-moment acquisition proposals and asymptotic confidence intervals for provably unbiased, minimum-variance model evaluation.**

## Method

### Overall Architecture
PPAT considers an unlabelled test pool $\mathcal{D}=\{\mathbf{x}_1,\dots,\mathbf{x}_N\}$ of size $N$ and a fixed target model $f$. The goal is to estimate the ground-truth test pool risk $R = \frac{1}{N}\sum_{i=1}^N \ell_i$ (where $\ell_i = \mathcal{L}(f(\mathbf{x}_i), y_i)$) under a restricted labelling budget $M \ll N$. The framework first evaluates a cheap proxy model $g$ across all test inputs to obtain proxy labels $\widetilde{y}_i = g(\mathbf{x}_i)$, computing proxy losses $\widetilde{\ell}_i = \mathcal{L}(f(\mathbf{x}_i), \widetilde{y}_i)$ and their full-pool average $\widetilde{R} = \frac{1}{N}\sum_{i=1}^N \widetilde{\ell}_i$. In each sequential acquisition round, PPAT samples an unlabelled instance using a proposal distribution that minimises the conditional variance of the residualised loss based on a Bayesian surrogate's predictive second moment. After querying true labels, PPAT combines the observed losses with the control variate governed by a tuning parameter $\lambda$ to yield an unbiased risk estimate and tight asymptotic confidence intervals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabelled Test Pool D & Target Model f<br/>N test instances under budget M"] --> B["Control-Variate Residualisation<br/>Proxy g yields centred proxy loss"]
    B --> C["Residual-Adaptive Sampling Proposal<br/>Surrogate posterior second moment Q"]
    C -->|Sequential query of ground-truth labels| D["Adaptive Strength Tuning & Asymptotic CI<br/>Online λ update, unbiased risk & CI"]
```

### Key Designs

**1. Control-Variate Residualisation: Correcting the LURE Estimator with Zero-Mean Proxies**
Standard active testing estimators evaluate the raw loss $\ell_i$, leading to substantial estimation variance when individual losses vary widely; directly replacing labels with proxy predictions introduces irreducible bias. To solve this dilemma, PPAT reformulates the test pool risk identically in terms of residualised losses: for any tuning parameter $\lambda \in \mathbb{R}$, define the centred proxy term $c_i = \widetilde{\ell}_i - \widetilde{R}$. Since $\frac{1}{N}\sum_{i=1}^N c_i \equiv 0$, the exact test risk satisfies $R = \frac{1}{N}\sum_{i=1}^N (\ell_i - \lambda c_i)$. Applying the LURE importance weights $V_m$ to these residualised losses gives the PPAT estimator:
$$\widehat{R}_{\mathrm{PPAT}}(\lambda) = \frac{1}{M}\sum_{m=1}^M V_m (\ell_{I_m} - \lambda (\widetilde{\ell}_{I_m} - \widetilde{R})) = \widehat{R}_{\mathrm{LURE}} - \lambda \widehat{C}_{\mathrm{LURE}}$$
where $V_m = 1 + \frac{N-M}{N-m}\left(\frac{1}{(N-m+1)Q_m(I_m)} - 1\right)$ accounts for adaptive sampling without replacement. Because the control variate $\widehat{C}_{\mathrm{LURE}} = \frac{1}{M}\sum_{m=1}^M V_m c_{I_m}$ has an expectation of identically zero, PPAT inherits the exact finite-sample unbiasedness of LURE ($\mathbb{E}[\widehat{R}_{\mathrm{PPAT}}(\lambda)] = R$) for any fixed $\lambda$. Whenever the proxy loss correlates positively with the true loss, selecting $\lambda \in (0, 2\lambda^\star)$ strictly reduces variance over LURE, achieving a optimal variance reduction factor of $(1-\rho^2)$ at $\lambda^\star = \frac{\mathrm{Cov}(\widehat{R}_{\mathrm{LURE}}, \widehat{C}_{\mathrm{LURE}})}{\mathrm{Var}(\widehat{C}_{\mathrm{LURE}})}$.

**2. Residual-Adaptive Sampling Proposal: Variance Minimisation via Second-Moment Scores**
Applying a control-variate estimator while retaining sampling proposals tailored to the raw loss $\ell_i$ creates a structural mismatch: sampling focuses on points with large raw losses rather than large residual errors. To align sampling with the estimator, PPAT derives the myopic oracle proposal that minimises the conditional sampling variance of the residualised objective:
$$Q_{m,\lambda}^\star(i) = \frac{|\ell_i - \lambda c_i|}{\sum_{j \in S_m} |\ell_j - \lambda c_j|}$$
Because the ground-truth labels are unknown for unqueried instances, substituting a surrogate expectation directly into the absolute-value oracle induces Jensen bias. Instead, the conditional variance upper bound is quadratic in the residual loss, governed by the second moment $\mathbb{E}[(\ell_i - \lambda c_i)^2]$. PPAT therefore defines the surrogate score via root-mean-square expectation under the surrogate predictive distribution $\pi_m(Y \mid \mathbf{x}_i)$: $a_{m,\lambda}(i) = \sqrt{\mathbb{E}_{Y \sim \pi_m(\cdot \mid \mathbf{x}_i)}[(\mathcal{L}(f(\mathbf{x}_i), Y) - \lambda c_i)^2]}$. Under mean squared error and a Gaussian surrogate $\mathcal{N}(\mu_{m,i}, \sigma_{m,i}^2)$, this proposal resolves analytically into:
$$Q_{m,\lambda}^{\mathrm{PPAT}}(i) \propto \sqrt{2\sigma_{m,i}^4 + 4\sigma_{m,i}^2(\mu_{m,i} - f_i)^2 + \left(\sigma_{m,i}^2 + (\mu_{m,i} - f_i)^2 - \lambda c_i\right)^2}$$
This formulation favours instances where the surrogate has high epistemic uncertainty ($\sigma_{m,i}^2$), instances where the surrogate sharply disagrees with the evaluated model ($(\mu_{m,i} - f_i)^2$), and instances where the expected loss deviates substantially from the proxy correction $\lambda c_i$, precisely capturing the points most critical for shrinking residual variance.

**3. Adaptive Strength Tuning & Asymptotically Valid Confidence Intervals**
The oracle variance-minimising coefficient $\lambda^\star$ cannot be computed from a single active testing run because it depends on the sampling distribution induced across sequential rounds. PPAT addresses this through two practical options: first, heuristic fixed choices such as $\lambda=1.0$ (guaranteed to reduce variance when correlation $\rho > 0.5$) and $\lambda=0.5$ (effective for $\rho > 0.25$); second, an online target $\lambda^\dagger = \arg\min_{\lambda} \frac{1}{N}\sum_{i=1}^N (\ell_i - \lambda c_i)^2$ that flattens pool-wide residuals. The numerator of $\lambda^\dagger$ is estimated online from acquired labels via LURE weighting:
$$\widehat{\lambda}_M = \frac{M^{-1}\sum_{m=1}^M V_m \ell_{I_m} c_{I_m}}{N^{-1}\sum_{i=1}^N c_i^2}$$
To prevent sampling instabilities, $\widehat{\lambda}_M$ is updated in batches every $k=100$ acquisitions. Crucially, addressing the longstanding absence of theoretical uncertainty quantification in active testing, PPAT establishes asymptotic normality via the martingale central limit theorem under the regime $N_M / M \to \alpha > 1$: $\sqrt{M}\{\widehat{R}_{M,\mathrm{PPAT}}(\lambda) - R_M\} \Rightarrow \mathcal{N}(0, \sigma_{\mathrm{PPAT}}^2(\lambda))$. This immediately yields valid asymptotic $(1-\delta)$-confidence intervals:
$$\widehat{R}_{M,\mathrm{PPAT}}(\lambda) \pm z_{1-\delta/2} \frac{\widehat{\sigma}_M(\lambda)}{\sqrt{M}}$$
where $\widehat{\sigma}_M^2(\lambda) = \frac{1}{M}\sum_{m=1}^M \gamma_{M,m}^2 (A_m(\lambda) - \widehat{R}_{M,\mathrm{PPAT}}(\lambda))^2$ is computed directly from observed labels, providing rigorous frequentist coverage guarantees without expensive bootstrapping.

### Loss & Training
PPAT operates as a post-hoc evaluation framework and requires no parameter updates for the target model $f$. The surrogate model $\pi_m$ is updated sequentially: in regression benchmarks, Gaussian process or Bayesian linear regression surrogates are updated after each newly acquired label; in image classification, a Laplace-approximated Bayesian neural network on frozen CLIP embeddings is kept fixed during acquisition to ensure compute efficiency. To satisfy the overlap condition and prevent degenerate proposal weights, practical sampling employs a uniform mixture: $Q_m(i) \leftarrow (1-\varepsilon)Q_{m,\lambda}^{\mathrm{PPAT}}(i) + \frac{\varepsilon}{|S_m|}$ with exploration parameter $\varepsilon \in (0, 1)$.

## Key Experimental Results

### Main Results
On tabular regression (Keggdirected, evaluated with a Gaussian process model and TabPFN-2.5 proxy) and image classification (CIFAR-10, evaluated with a linear classifier on CLIP embeddings and zero-shot ViT-L-14 CLIP proxy) under labelling budget $M=500$ across 1000 independent trials (nominal coverage $90\%$ at $\delta=0.1$):

| Method | Keggdirected Med. Sq. Error | Keggdirected Mean CI Width | Keggdirected Coverage | CIFAR-10 Med. Sq. Error | CIFAR-10 Mean CI Width | CIFAR-10 Coverage |
|---|---|---|---|---|---|---|
| Random (Uniform w/o Replacement) | $4.1 \times 10^{-4}$ | $0.72$ | $0.084$ | $1.3 \times 10^{-3}$ | $0.17$ | $0.83$ |
| LURE (Kossen et al., 2021) | $1.4 \times 10^{-5}$ | $0.019$ | $0.89$ | $2.5 \times 10^{-3}$ | $0.19$ | $0.68$ |
| ASE (Kossen et al., 2022) | $3.2 \times 10^{-2}$ | — | — | $2.6 \times 10^{-3}$ | — | — |
| ASI (Zrnic and Candès, 2024a) | $4.5 \times 10^{-5}$ | $0.049$ | $0.99$ | $9.8 \times 10^{-5}$ | $0.065$ | $0.98$ |
| **PPAT ($\lambda=1.0$)** | $\mathbf{4.0 \times 10^{-6}}$ | $\mathbf{0.010}$ | $0.90$ | $1.7 \times 10^{-4}$ | $\mathbf{0.065}$ | $0.90$ |
| **PPAT ($\lambda=0.5$)** | $1.1 \times 10^{-5}$ | $\mathbf{0.010}$ | $0.89$ | $\mathbf{1.0 \times 10^{-4}}$ | $0.074$ | $0.90$ |
| **PPAT ($\lambda=\widehat{\lambda}_M$)** | $4.8 \times 10^{-6}$ | $\mathbf{0.010}$ | $0.88$ | $1.2 \times 10^{-4}$ | $0.071$ | $0.89$ |

*(Note: ASE produces biased interpolation estimates without valid confidence intervals; standard errors below $10^{-3}$ are reported as precise values.)*

### Ablation Study
To isolate the distinct contributions of the residual-powered estimator versus the adaptive proposal, and to test robustness across proxy qualities, ablations were conducted on CIFAR-10 and Keggdirected (median squared error over 1000 trials):

| Config | Keggdirected Med. Error | CIFAR-10 Med. Error | Bias & Mechanism Notes |
|---|---|---|---|
| Full PPAT ($\lambda=1.0$) | $\mathbf{4.0 \times 10^{-6}}$ | $1.7 \times 10^{-4}$ | Strictly unbiased; dual-engine synergy of residual CV and adaptive proposal |
| PPAT Proposal + LURE Estimator | $1.5 \times 10^{-5}$ | $2.2 \times 10^{-3}$ | Unbiased; lacks control variate correction, variance increases sharply |
| PPAT Proposal + Empirical Average | $8.7 \times 10^{-4}$ | $4.1 \times 10^{-3}$ | **Heavily biased**; non-uniform adaptive sampling without importance weighting |
| LURE Proposal + PPI Estimator | $8.2 \times 10^{-6}$ | $5.3 \times 10^{-4}$ | Unbiased; sampling proposal targets raw loss rather than residuals |
| Random Sampling + PPI Estimator | $2.8 \times 10^{-5}$ | $7.8 \times 10^{-4}$ | Unbiased; lacks active acquisition guidance, slower error convergence |
| Direct Proxy Imputation (Zero-shot) | $1.8 \times 10^{-3}$ | $8.9 \times 10^{-3}$ | **Persistently biased**; no label queries, locked to proxy misspecification |
| Weaker Proxy (TabPFN-2.0 / ViT-B-32) | $6.1 \times 10^{-6}$ | $2.1 \times 10^{-4}$ | Unbiased; gracefully handles lower proxy correlation, still dominates LURE |

### Key Findings
- **Synergy of Estimator and Proposal**: Ablating either the control-variate estimator or the matched proposal demonstrates that PPAT's gains do not stem from either component alone, but rather from aligning the sequential sampling rule with the residualised control-variate objective.
- **Robustness Against Surrogate Degradation in High Dimensions**: On CIFAR-10 and Tiny-ImageNet, vanilla LURE underperforms random sampling because Laplace BNN surrogates struggle on high-dimensional representations, generating destabilising importance weights. PPAT circumvents this by reweighting residual losses whose reduced scale prevents weight-induced variance explosion.
- **Tightly Calibrated Confidence Intervals**: PPAT attains the target $90\%$ coverage level significantly faster than competing active testing baselines, while simultaneously halving the average confidence interval width compared to LURE.

## Highlights & Insights
- **Theoretical Bridge Between PPI and Active Testing**: Unifies prediction-powered semi-supervised inference with sampling without replacement, constructing a closed-form estimator that simultaneously guarantees finite-sample unbiasedness and variance reduction.
- **Second-Moment Proposal Derivation**: Identifies the Jensen bias issue inherent in heuristic absolute-value oracle proposals, demonstrating that variance upper-bounding rigorously requires second-moment root-mean-square scoring.
- **Model-Agnostic Plug-and-Play Utility**: Compatible with diverse black-box predictors (from tabular foundation models to vision-language models), requiring only unlabelled forward passes to unlock substantial evaluation savings.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Asymptotic normality and confidence interval guarantees rely on large-sample martingale arguments, which may exhibit mild under-coverage in ultra-low budget regimes ($M < 30$) or highly heavy-tailed loss distributions.
- **Practical Considerations**: The online estimator $\widehat{\lambda}_M$ requires batching (e.g. updating every $k=100$ labels) to prevent sampling instabilities, which may slightly delay convergence on very small sample budgets.
- **Future Directions**: Deriving finite-sample, non-asymptotic concentration bounds (e.g., empirical Bernstein martingale inequalities) and extending PPAT to closed-loop regimes where proxy models are fine-tuned online on acquired labels.

## Related Work & Insights
- **vs LURE (Farquhar et al., 2021; Kossen et al., 2021)**: LURE applies importance weights directly to raw losses, suffering from variance spikes when surrogates fail; PPAT uses centred proxy predictions to residualise the loss, suppressing variance and introducing the first theoretical confidence intervals.
- **vs ASE (Kossen et al., 2022)**: ASE abandons importance sampling in favour of full-pool surrogate imputation, introducing persistent finite-sample bias; PPAT preserves finite-sample unbiasedness across all budgets.
- **vs ASI (Zrnic and Candès, 2024a)**: ASI addresses active statistical M-estimation in streaming settings; PPAT targets pool-based model evaluation, exploiting full-pool unlabelled distributions to achieve superior label efficiency and narrower confidence intervals in finite pools.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of control variates into active testing with first-of-its-kind asymptotic CIs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across tabular and vision benchmarks, ablation studies, and coverage analysis]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear mathematical exposition with rigorous proofs and intuitive explanations]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, label-efficient, and provably reliable framework for modern AI model evaluation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Prediction-Powered Adaptive Shrinkage Estimation](../../ICML2025/others/prediction-powered_adaptive_shrinkage_estimation.md)
- [\[NeurIPS 2026\] Neural Field Thermal Tomography: A Differentiable Physics Framework for Non-Destructive Testing](https://en.papernotes.org/NeurIPS2026/others/neural_field_thermal_tomography_a_differentiable_physics_framework_for_non_/)
- [\[NeurIPS 2026\] Fixed-Size Active Statistical Inference](https://en.papernotes.org/NeurIPS2026/learning_theory/fixed-size_active_statistical_inference/)
- [\[NeurIPS 2026\] when do prophets profit in prediction markets](https://en.papernotes.org/NeurIPS2026/others/when_do_prophets_profit_in_prediction_markets/)
- [\[NeurIPS 2026\] Playing ZendoWorld: Challenging AI Agents on Active Visual Concept Induction](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/playing_zendoworld_challenging_ai_agents_on_active_visual_concept_induction/)

</div>

<!-- RELATED:END -->
