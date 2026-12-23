---
title: >-
  [Paper Note] Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges
description: >-
  [ICLR 2027][LLM Evaluation][LLM-as-a-Judge] Shows that post-hoc regularized beta calibration of the full multi-judge panel consistently outperforms accuracy-ranked top-k judge pruning across four labeled benchmarks, halving NLL on RewardBench 2 (0.006 vs. 0.013).
tags:
  - ICLR 2027
  - LLM Evaluation
  - LLM-as-a-Judge
  - Probability Calibration
  - Multi-Judge Aggregation
date: 2026-12-19
content_hash: af6130f0dc204a4b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/) for clean math rendering, diagrams, and cross-venue search.

# Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges

**Conference**: ICLR 2027  
**arXiv**: [2605.09702](https://arxiv.org/abs/2605.09702)  
**OpenReview**: [https://openreview.net/forum?id=FLA6ijL5BE](https://openreview.net/forum?id=FLA6ijL5BE)  
**Area**: LLM Evaluation  
**Keywords**: LLM-as-a-Judge, Probability Calibration, Multi-Judge Aggregation, Beta Calibration, Conformal Prediction  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/](https://en.papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/)  

## TL;DR
In labeled pairwise evaluation with multiple LLM or reward-model judges, aggregating the full judge panel and applying regularized beta calibration consistently beats accuracy-ranked top-k pruning—halving negative log-likelihood (NLL) on RewardBench 2 from 0.013 (Top-5) to 0.006—backed by oracle monotonicity, a Calibrated Jury Theorem, and calibration-set scope diagnostics.

## Background & Motivation
Pairwise evaluation by multiple LLM judges or reward models has become the standard workflow for benchmarking large language models, training reward models, and aggregating crowdsourced annotations. Judge quality varies widely: LLM judges suffer from position and verbosity biases, while reward models span from near-random to near-expert accuracy. The prevailing heuristic is to curate a small panel of top-k judges ranked by validation accuracy and discard weaker ones. When the sole objective is point accuracy, pruning makes intuitive sense because removing noisy voters prevents them from dragging down majority voting.

However, modern evaluation pipelines increasingly require calibrated confidence estimates—probabilities satisfying $\mathbb{P}(z_t=1 \mid \hat{p}_t = p) \approx p$—rather than bare winner predictions, to support selective abstention, confidence routing, and risk-controlled decisions. This exposes a subtle tension: uncalibrated heterogeneity-aware aggregators (such as Bayesian one-coin or Dawid-Skene EM) become severely overconfident when combining many judges, making accuracy-based pruning appear superior before calibration. Yet once a held-out labeled calibration split is available, discarding weaker judges throws away valuable disagreement signals on difficult items as well as systematic biases that could be learned or inverted.

Examining this tradeoff through strictly proper scoring rules while holding the aggregation and calibration families fixed, the paper tests full-panel inclusion directly against accuracy-ranked and search-based curation. **Core idea: when labeled calibration data is available, retain all parseable, non-redundant judges through heterogeneity-aware Bayesian aggregation followed by elastic-net regularized beta calibration and calibration-only scope diagnostics, rather than pruning weak judges by point accuracy.**

## Method

### Overall Architecture
Given verdict matrices from $K$ judges across $N$ pairwise comparisons (allowing missing verdicts denoted by $-1$) and a held-out labeled calibration split, the method executes a four-stage statistical pipeline whose nested model spaces satisfy $\mathcal{M}_\omega \subset \mathcal{M}_{\omega,\delta} \subset \mathcal{M}_{\omega,\delta,G}$. Before running the pipeline, three calibration-set diagnostics verify whether full-panel inclusion is safe; the retained panel (all $K$ judges by default) then passes through heterogeneity-aware Bayesian aggregation, optional residual bias correction, elastic-net regularized beta calibration, and an optional split-conformal wrapper that produces finite-sample prediction sets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Judge Verdict Matrix<br/>+ Labeled Calibration Split"] --> B["Scope Diagnostics<br/>P1 Parseability / P2 Non-Saturation / P3 Compatibility"]
    B -->|Default Retain Full Panel| C["Heterogeneity-Aware Bayesian Aggregation<br/>Integrated One-Coin Log-Odds"]
    C --> D["Residual Bias Correction<br/>Platt / Feature-Conditioned Logit Map"]
    D --> E["Regularized Beta Calibration<br/>Asymmetric Dual-Slope + Elastic Net"]
    E --> F["Split Conformal Wrapper<br/>Finite-Sample 1-alpha Coverage Sets"]
    F --> G["Calibrated Probabilities & Prediction Sets"]
```

### Key Designs

**1. Scope Diagnostics: Calibration-only guardrails defining when full inclusion is safe**

Full-panel inclusion is not an unconditional mandate to keep broken judges—severe parsing failures or heavily redundant pools already sitting at the calibration floor can turn added votes into pure measurement noise. The paper introduces three conservative checks evaluated strictly on the calibration split: (P1) parseability, requiring at least a 90% parsed verdict rate per judge (filtering judges below roughly 70% or reliably below chance, $\hat{a}_k < 0.5 - 2\widehat{\mathrm{se}}_k$); (P2) non-saturation, checking whether calibrated NLL remains above the sharpness floor $\epsilon^\star \approx 0.005$; and (P3) aggregator compatibility, verifying whether missingness patterns match the default aggregator (switching from Bayesian one-coin to Dawid-Skene EM when partially missing judges perturb a large full-coverage pool). These checks translate theoretical monotonicity into an actionable default rule.

**2. Heterogeneity-Aware Bayesian Aggregation: Log-odds weighting that preserves disagreement and flips anti-experts**

Uniform majority voting or linear accuracy weighting compresses the $K$-dimensional verdict matrix into a lossy scalar vote fraction that no univariate post-hoc calibrator can repair. The default Step 1 aggregator ($\mathcal{M}_\omega$) uses a closed-form integrated Bayesian one-coin model: from each judge's correct count $c_k$ and non-missing count $n_k$ on the calibration split, its accuracy receives a Beta posterior $a_k \sim \mathrm{Beta}(c_k+1, n_k-c_k+1)$, yielding the posterior predictive probability:

$$P(z_t=1 \mid \mathbf{y}_t) = \sigma\!\left(\sum_{k \in J_t} \log\frac{\mathbb{E}[a_k^{y_{tk}}(1-a_k)^{1-y_{tk}}]}{\mathbb{E}[a_k^{1-y_{tk}}(1-a_k)^{y_{tk}}]}\right)$$

Equivalently, judge $k$ adds $\log(\alpha_k/\beta_k)$ for a positive vote and $\log(\beta_k/\alpha_k)$ for a negative vote (with $\alpha_k=c_k+1, \beta_k=n_k-c_k+1$), automatically skipping missing entries. Near-random judges ($a_k \approx 0.5$) receive near-zero weight, below-chance "anti-expert" judges receive negative weight that flips their verdicts, and cross-judge disagreement naturally moderates the log-odds magnitude on hard items. Theoretically, Proposition 1 shows that oracle-calibrated Brier and NLL risk is monotone non-increasing in the judge set whenever added judges carry positive conditional mutual information, and Theorem 1 (Calibrated Jury Theorem) proves an exponential error bound where a judge with accuracy $p_k=0.3$ contributes the exact same exponent $C_k = -\frac{1}{2}\log(1-(2p_k-1)^2)$ as one with $p_k=0.7$.

**3. Residual Bias Correction: Low-capacity post-hoc adjustment for global and feature-level shift**

Even with reliability-weighted log-odds, inter-judge correlation from shared backbones or prompts causes systematic scale inflation and shift in the Step 1 posterior. Step 2 expands the model class to $\mathcal{M}_{\omega,\delta}$ via Platt-style logistic regression, $\text{logit}(\hat{p}_t^{\text{corr}}) = a \cdot \text{logit}(\hat{p}_t) + b$, and optionally conditions on item-level covariates such as topic or judge agreement, $\text{logit}(\hat{p}_t^{\text{corr}}) = a \cdot \text{logit}(\hat{p}_t) + \mathbf{x}_t^\top \boldsymbol{\gamma} + b$. Because $\mathcal{M}_\omega \subset \mathcal{M}_{\omega,\delta}$ is strictly nested, Theorem 2 ensures asymptotic proper-scoring risk cannot increase.

**4. Regularized Beta Calibration: Asymmetric dual-slope calibration with elastic-net shrinkage**

Empirical ablations show that the dominant failure mode of raw log-odds aggregation is extreme, asymmetric overconfidence (raw NLL exceeding 1.2), which single-slope temperature scaling or two-parameter Platt scaling often fails to correct (with Platt frequently collapsing to the identity under nested splits). Step 3 applies three-parameter beta calibration ($\mathcal{M}_{\omega,\delta,G}$):

$$g(p) = \sigma\!\left(a \cdot \log p + b \cdot \log(1-p) + c\right)$$

Untying $a$ and $b$ generalizes Platt scaling ($b=-a$) and the identity map ($a=1, b=-1, c=0$), allowing separate tail corrections for confident positives and confident negatives. Because aggregated judge scores are discrete and concentrated, unregularized beta calibration and isotonic regression overfit by memorizing the calibration split; the authors therefore regularize deviations from the identity with an elastic-net penalty $\lambda[\alpha(|a-1|+|b+1|+|c|) + (1-\alpha)((a-1)^2+(b+1)^2+c^2)]$ ($\alpha=0.5, \lambda=0.01$ in all main experiments). This single step drives the primary 1–2 order-of-magnitude NLL drop while preserving raw ranking (Spearman $\rho \approx 0.94$).

**5. Split Conformal Wrapper: Distribution-free finite-sample coverage guarantees**

When downstream workflows require formal statistical coverage rather than point probabilities alone, Step 4 uses a disjoint conformal calibration slice to compute nonconformity scores $s_t = 1 - \hat{p}_t^{\text{final}}(z_t)$ from Step 3 probabilities. Taking the empirical $\lceil(1-\alpha)(n_{\text{conf}}+1)\rceil / n_{\text{conf}}$ quantile $\hat{q}_{1-\alpha}$ yields prediction sets $\mathcal{C}(x_t) = \{z : 1 - \hat{p}_t^{\text{final}}(z) \le \hat{q}_{1-\alpha}\}$, providing finite-sample marginal coverage of at least $1-\alpha$ without altering upstream calibrated probabilities or point accuracy.

### Loss & Training
All post-hoc calibration maps are fit strictly on the labeled calibration split by minimizing clipped binary negative log-likelihood (probabilities clipped to $[0.001, 0.999]$ for numerical stability). Main experiments average over 100 random 50/50 calibration/evaluation splits, while aggregator-vs-calibrator ablations enforce a strict nested 70/30 sub-split within the calibration half to prevent leakage. Separately, a diagnostic 2PL item response theory (IRT) model $P(\text{correct} \mid j,i) = \sigma(\alpha_j(\theta_j-\beta_i))$ is fit (outside Steps 1–4) to decompose logit-scale variance, showing that judge heterogeneity accounts for 84.3%–99.8% of total variance across benchmarks.

## Key Experimental Results

### Main Results
Experiments span four labeled pairwise benchmarks—JudgeBench (350 pairs, $K=38$), RewardBench (2,985 pairs, $K=104$), RewardBench 2 (1,865 pairs, $K=174$), and LLMBar (419 pairs, $K=53$)—using 100 random 50/50 splits and elastic-net beta calibration ($\lambda=0.01$). The table below summarizes paired-permutation evidence comparing calibrated full-panel inclusion (All) against accuracy-ranked top-$k$ pruning ($\Delta = \text{NLL}_{\text{Top-}k} - \text{NLL}_{\text{All}}$; positive favors inclusion):

| Dataset | Total Judges $K$ | Top-3 vs. All ($\Delta$ / $t$) | Top-5 vs. All ($\Delta$ / $t$) | Top-10 vs. All ($\Delta$ / $t$) | All Calibrated NLL |
|---------|------------------|--------------------------------|--------------------------------|---------------------------------|--------------------|
| JudgeBench | 38 | $+0.003$ ($t=11.7^{***}$) | $+0.003$ ($t=10.8^{***}$) | $+0.001$ ($t=4.0^{***}$) | 0.016 |
| RewardBench | 104 | $+0.003$ ($t=27.2^{***}$) | $+0.002$ ($t=18.3^{***}$) | $+0.001$ ($t=12.9^{***}$) | 0.006 |
| RewardBench 2 | 174 | $+0.009$ ($t=71.6^{***}$) | $+0.007$ ($t=57.8^{***}$) | $+0.006$ ($t=44.4^{***}$) | 0.006 |
| LLMBar | 53 | $+0.004$ ($t=16.6^{***}$) | $+0.003$ ($t=9.8^{***}$) | $-0.001$ ($t=-2.7^{\text{ns}}$) | 0.012 |

Under stricter same-pipeline subset search (refitting Bayes + Beta per candidate subset), forward beam search (width 3) loses to full inclusion on every full panel ($\Delta \in [+0.0010, +0.0040]$), while backward greedy elimination at best ties inclusion and still retains 68%–91% of judges on average. After deduplicating JudgeBench into 9 model families (one representative per family), full inclusion ($K=38$, NLL 0.0157) still significantly outperforms the family-deduplicated panel ($K=9$, NLL 0.0185; $t=10.0, p<0.001$).

### Ablation Study
The nested 70/30 aggregator $\times$ calibrator grid (100 splits, NLL) below illustrates both the calibration reversal and the dominance of calibrator capacity over aggregator choice:

| Config (Aggregator) | JB (Uncal.) | RB (Uncal.) | RB2 (Uncal.) | JB (+Beta $\lambda=0.01$) | RB (+Beta $\lambda=0.01$) | RB2 (+Beta $\lambda=0.01$) | Note |
|---------------------|-------------|-------------|--------------|---------------------------|---------------------------|----------------------------|------|
| Majority Vote | 0.568 | 0.348 | 0.629 | 0.023 | 0.020 | 0.021 | Uniform voting discards reliability; still trails after calibration |
| Accuracy-Wt | 0.557 | 0.313 | 0.596 | 0.023 | 0.020 | 0.020 | Linear accuracy weights behave similarly to majority vote |
| Log-Odds | 1.231 | 0.415 | 1.627 | 0.016 | **0.006** | 0.006 | Severe raw overconfidence; strong once beta-calibrated |
| Dawid-Skene EM | 1.682 | 0.470 | 1.876 | **0.014** | 0.006 | **0.005** | Most robust to partial missingness; matches Bayes after calibration |
| Bayes One-Coin | 1.218 | 0.411 | 1.454 | 0.016 | 0.006 | 0.006 | Default closed-form heterogeneity-aware aggregator |
| Top-3 + Bayes | 0.497 | 0.200 | 0.520 | 0.019 | 0.008 | 0.014 | Best uncalibrated NLL, but clearly worse after calibration |
| Top-5 + Bayes | 0.583 | 0.214 | 0.679 | 0.019 | 0.007 | 0.013 | Over 2x higher calibrated NLL than full panel on RewardBench 2 |
| Top-10 + Bayes | 0.795 | 0.257 | 0.861 | 0.017 | 0.007 | 0.011 | Approaches full panel as $k$ grows, but still trails |

In the step-by-step pipeline ablation on JudgeBench (Appendix H.10), raw Bayesian One-Coin yields NLL 1.219 (Brier 0.230, ECE 0.261, GT Acc 74.1%), beta calibration slashes NLL by 93% to 0.084 (Brier 0.018, ECE 0.073), and split conformal wrapping preserves all point metrics while adding coverage guarantees. In the calibrator-design ablation (Appendix H.12), unregularized beta and isotonic regression overfit discrete aggregated scores and destroy rank discrimination, temperature scaling cannot fix asymmetric miscalibration (JB NLL 0.545), and elastic-net beta ($\lambda=0.01$) achieves the best NLL-to-discrimination balance.

### Key Findings
- **Post-hoc calibration is the main lever, yet heterogeneity-aware aggregation remains essential**: Beta calibration reduces NLL by 1–2 orders of magnitude across every aggregator (0.20–1.88 down to 0.005–0.023), while Bayes One-Coin and Dawid-Skene still cut calibrated NLL by 30%–70% compared to calibrated vote fraction because they preserve per-judge reliability.
- **High label efficiency and the $n_{\text{cal}} \approx 30$ transition**: Across label-budget sweeps (joint $p<10^{-4}$ via Gaussian multiplier bootstrap on all four datasets), full inclusion dominates at every budget—reaching NLL 0.01 on RewardBench with 75 labels versus >300 for Top-5. The sharp NLL drop near $n_{\text{cal}} \approx 30$ occurs specifically for beta calibration (not Platt or temperature scaling), reflecting identifiability of its three parameters.
- **Largest gains on hard items and downstream selective prediction**: Stratifying JudgeBench by judge agreement shows hard items (bottom tercile) drop from NLL 3.47 to 0.038 (98.9% reduction), whereas easy items start near 0.001. In selective prediction, beta-calibrated panels reach AUAC 0.994–0.999 across benchmarks versus 0.811–0.970 uncalibrated.
- **Sharp failure boundaries and null results on subjective preference data**: The sole non-significant comparison is LLMBar Top-10 ($t=-2.7^{\text{ns}}$), driven by two below-chance GPU judges (41%, 45%) and one Llama 3.1 8B judge with 54% parseability. Separately, across six subjective preference datasets (MT-Bench, PRISM, Arena, etc.), comparison-level exogenous reliability weighting is statistically equivalent to zero (TOST $p<0.001$), confirming that gains come from per-judge modeling rather than item-level proxies.

## Highlights & Insights
- **Counterintuitive calibration reversal backed by rigorous inference**: Pruning weak judges looks beneficial before calibration solely because raw multi-judge log-odds are overconfident; holding the calibrator fixed flips the ranking completely, and the authors verify significance via item-level paired permutations and simultaneous Gaussian multiplier bootstraps rather than naive split-level $t$-tests.
- **Reframing anti-experts as learnable signal**: The Calibrated Jury Theorem clarifies that only an exact $p_k=0.5$ coin flip carries zero information—systematically wrong judges contribute positive exponential error reduction once inverted by negative log-odds weights, an insight transferable to weak supervision, crowdsourcing, and reward-model ensembling.
- **Pragmatic, non-dogmatic deployment guardrails**: Rather than claiming inclusion always wins, the paper diagnoses RewardBench 2's redundancy-induced saturation via IRT variance decomposition and provides calibration-only P1–P3 diagnostics plus a clean fallback to Dawid-Skene EM.

## Limitations & Future Work
- **Requires a representative labeled calibration split**: The workflow applies to labeled evaluation benchmarks rather than open-ended preference settings without ground truth. Grouped difficulty splits further show that calibrating only on easy items transfers poorly to hard items (NLL 3.49 to 0.49), so calibration splits must randomly span the full difficulty spectrum.
- **Conditional independence gap between theory and practice**: Proposition 1 and Theorem 1 assume conditionally independent one-coin judges; while family-deduplication experiments confirm robustness under real-world judge correlation, explicitly modeling shared-backbone covariance inside the closed-form aggregator and theory remains open.
- **Inference cost and latency are not jointly optimized**: Running 38–174 judges incurs far higher compute than querying a Top-5 subset in production. Combining full-panel calibration insights with cost-aware subset selection or adaptive escalation routing (querying cheap diverse judges first and escalating uncertain items) is a natural next step.

## Related Work & Insights
- **vs Dawid-Skene EM / CARE**: Classical crowdsourcing (Dawid-Skene) and recent unsupervised LLM-judge aggregators (such as CARE) estimate judge reliability and correlation without ground-truth labels; this paper targets the small labeled-calibration regime and shows that once beta calibration is applied, closed-form Bayesian one-coin and Dawid-Skene become statistically indistinguishable, making panel retention and post-hoc calibration the decisive levers.
- **vs Prediction-Powered Ranking / Trust-or-Escalate**: Both lines also exploit small labeled calibration sets, focusing respectively on confidence regions for model rankings or cascading from cheap to expensive judges; this paper complements them by resolving whether a fixed calibration budget should be spent on calibrating all judges or pruning to an accuracy-ranked subset.
- **vs Single-Judge Calibration (Linear Probes / Token Entropy)**: Single-judge calibration extracts better confidence scores from one model's hidden states or token distributions, whereas this work operates at the panel aggregation and distribution-calibration layer; the two approaches compose naturally.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp, counterintuitive discovery and theoretical explanation of the calibration reversal in multi-judge LLM evaluation, built from clean combinations of established statistical tools.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks, stronger subset-search baselines, family deduplication, label-budget sweeps, simultaneous inference, and subjective-preference null tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp notation, transparent scope boundaries, and exemplary statistical rigor throughout both the main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Directly actionable for LLM-as-a-judge and reward-model evaluation pipelines, offering a simple default recipe and concrete P1–P3 diagnostics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)
- [\[ECCV 2024\] Instance-dependent Noisy-label Learning with Graphical Model Based Noise-rate Estimation](../../ECCV2024/llm_evaluation/instance-dependent_noisy-label_learning_with_graphical_model_based_noise-rate_es.md)
- [\[ICLR 2027\] You Don't Need to Run Every Eval](you_dont_need_to_run_every_eval.md)
- [\[ICLR 2026\] Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges](../../ICLR2026/llm_evaluation/noisy_but_valid_robust_statistical_evaluation_of_llms_with_imperfect_judges.md)
- [\[ICLR 2027\] LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)

</div>

<!-- RELATED:END -->
