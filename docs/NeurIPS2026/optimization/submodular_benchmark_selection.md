---
title: >-
  [Paper Note] Submodular Benchmark Selection
description: >-
  [NeurIPS 2026][Optimization & Theory][Submodular Optimization] Formalizes LLM benchmark subset selection as submodular maximization under a multivariate Gaussian score model, contrasting greedy entropy and mutual information selection, and achieving imputation R² ≥ 0.91 with just 5 MMLU subjects.
tags:
  - "NeurIPS 2026"
  - "Optimization & Theory"
  - "Submodular Optimization"
  - "LLM Evaluation"
  - "Mutual Information"
  - "Gaussian Process"
  - "Matrix Imputation"
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/submodular_benchmark_selection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/submodular_benchmark_selection/) for clean math rendering, diagrams, and cross-venue search.

# Submodular Benchmark Selection

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02209](https://arxiv.org/abs/2605.02209)  
**OpenReview**: [https://openreview.net/forum?id=a2E0uvY4DZ](https://openreview.net/forum?id=a2E0uvY4DZ)  
**Code**: [https://github.com/smolix/benchmark-selection](https://github.com/smolix/benchmark-selection)  
**Area**: Optimization & Theory  
**Keywords**: submodular optimization, LLM evaluation, mutual information maximization, Gaussian process sensor placement, matrix imputation  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/submodular_benchmark_selection/](https://en.papernotes.org/NeurIPS2026/optimization/submodular_benchmark_selection/)  

## TL;DR
Formalizes LLM benchmark subset selection as submodular optimization under a multivariate Gaussian model, demonstrating that greedy mutual information selection vastly outperforms greedy entropy (pivoted Cholesky) for small subsets by directly capturing coupling with unselected benchmarks, achieving imputation $R^2 \ge 0.91$ with only 5 MMLU subjects.

## Background & Motivation
Comprehensive evaluation of large language models requires running hundreds of specialized benchmarks covering reasoning, domain knowledge, coding, agentic workflows, and safety (e.g., HELM, Open LLM Leaderboard, MMLU, MTEB). Each evaluation consumes hundreds of GPU hours, substantial wall-clock time, and human oversight. However, evaluation suites exhibit massive statistical redundancy: strong performance on one quantitative or verbal reasoning benchmark strongly correlates with performance on adjacent tasks, implying that the benchmark score space is embedded within a low-dimensional latent subspace.

Prior work has attempted to reduce evaluation burdens through intra-benchmark instance subsampling (e.g., tinyBenchmarks selecting ~100 questions) or black-box neural matrix completion (e.g., Sloth, BenchPress). However, these approaches lack principled, interpretable information-theoretic criteria for selecting entire evaluation suites. While the classical Gaussian process sensor placement framework (Guestrin et al., 2005) provides submodular selection guarantees in spatial domains, transplanting it to LLM benchmark selection introduces two fundamental obstacles: first, spatial sensor placement assumes a continuous stationary kernel prior, whereas LLM score matrices are discrete, empirical, and exhibit heavy non-random missingness across public leaderboards; second, benchmark selection aims to impute scores for unobserved tasks, creating a pronounced "surrogate gap" between maximizing selected-set uncertainty (entropy) and maximizing predictive coverage over the unobserved complement (mutual information).

To bridge this divide, this paper treats the model-by-benchmark evaluation matrix as independent draws from an underlying multivariate Gaussian distribution, formulating benchmark selection as discrete submodular maximization. **Core idea: formalize LLM benchmark selection as submodular optimization under a multivariate Gaussian score model, using EM covariance estimation with Ledoit-Wolf shrinkage to handle incomplete leaderboards, leveraging greedy mutual information to directly reward predictive coupling with unselected benchmarks, and establishing spectral residual diagnostics to guide subset sizing.**

## Method

### Overall Architecture
The framework provides an end-to-end pipeline spanning incomplete score covariance estimation, spectral budget diagnostics, greedy submodular benchmark selection, and closed-form Gaussian conditional score imputation. Given a score matrix $B \in \mathbb{R}^{M \times N}$ containing $M$ models evaluated across $N$ benchmarks with an observation mask $O \in \{0, 1\}^{M \times N}$, the system outputs an optimal benchmark subset $\mathcal{A} \subseteq \{1, \dots, N\}$ ($|\mathcal{A}| = k \ll N$) and predicts all missing scores for any newly evaluated model.

The execution pipeline consists of four coordinated stages: first, an EM algorithm under missing-at-random (MAR) assumptions estimates the mean vector $\boldsymbol{\mu}$ and covariance $\Sigma$, stabilized via Ledoit-Wolf shrinkage and positive semi-definite (PSD) projections; second, an empirical eigenspectrum analysis on the correlation matrix tracks cumulative explained variance against pivoted Cholesky residual traces to identify the intrinsic dimensionality; third, greedy submodular selection optimizes either joint entropy (pivoted Cholesky) or mutual information (coupling forward updates with complement precision solves); fourth, for any new test model, unobserved benchmark scores $\bar{\mathcal{A}} = \mathcal{V} \setminus \mathcal{A}$ are imputed via closed-form Gaussian conditional expectation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Score matrix B ∈ R^(M×N)<br/>across M models and N benchmarks (with missing mask O)"] --> B["1. Missing-Data EM Covariance Estimation<br/>E-step imputation moments + M-step covariance & LW shrinkage"]
    B --> C["2. Spectral & Pivoted-Cholesky Residual Diagnostics<br/>Analyze eigenvalue decay λ_j to determine compact budget k"]
    C --> D["3. Greedy Submodular Benchmark Selection<br/>Greedy Entropy (pivoted Cholesky) vs. Greedy Mutual Information"]
    D --> E["4. Gaussian Conditional Expectation Imputation<br/>Evaluate k benchmarks for new models and reconstruct full score profile"]
    E --> F["Output: Selected benchmark subset A & imputed scores for complement"]
```

### Key Designs

**1. Missing-Data EM Covariance Estimation: Reconstructing positive semi-definite geometry from sparse leaderboards**

Public model leaderboards (such as Open LLM Leaderboard or MTEB) are severely incomplete, as models are rarely evaluated across all historical benchmarks. Naive pairwise-complete covariance estimates $\hat{\Sigma}^{\mathrm{pw}}$ frequently lose positive semi-definiteness because each entry is estimated on a different model subset, causing matrix inversion to fail.

The paper addresses this via a Gaussian Expectation-Maximization (EM) algorithm under the missing-at-random (MAR) assumption. In the E-step, for each model $i$, conditional moments for missing benchmarks $\bar{\mathcal{B}}_i$ given observed benchmarks $\mathcal{B}_i$ are computed under current parameters $(\boldsymbol{\mu}^{(t)}, \Sigma^{(t)})$:
$$\mathbb{E}[B_{i, \bar{\mathcal{B}}_i} \mid B_{i, \mathcal{B}_i}] = \boldsymbol{\mu}_{\bar{\mathcal{B}}_i}^{(t)} + \Sigma_{\bar{\mathcal{B}}_i, \mathcal{B}_i}^{(t)} \left( \Sigma_{\mathcal{B}_i, \mathcal{B}_i}^{(t)} \right)^{-1} \left( B_{i, \mathcal{B}_i} - \boldsymbol{\mu}_{\mathcal{B}_i}^{(t)} \right)$$
$$C_i^{(t)} = \operatorname{Cov}(B_{i, \bar{\mathcal{B}}_i} \mid B_{i, \mathcal{B}_i}) = \Sigma_{\bar{\mathcal{B}}_i, \bar{\mathcal{B}}_i}^{(t)} - \Sigma_{\bar{\mathcal{B}}_i, \mathcal{B}_i}^{(t)} \left( \Sigma_{\mathcal{B}_i, \mathcal{B}_i}^{(t)} \right)^{-1} \Sigma_{\mathcal{B}_i, \bar{\mathcal{B}}_i}^{(t)}$$
In the M-step, completed data $\tilde{B}$ re-estimates the parameters, incorporating the conditional uncertainty correction $\frac{1}{M}\sum_{i=1}^M C_i^{(t)}$ to prevent underestimating residual variances:
$$\Sigma^{(t+1)} = \frac{1}{M} \bar{\tilde{B}}^\top \bar{\tilde{B}} + \frac{1}{M} \sum_{i=1}^M C_i^{(t)}$$
When $M < N$ or under high sparsity, Ledoit-Wolf linear shrinkage toward the scaled identity $(1-\alpha)\Sigma + \alpha (\operatorname{tr}(\Sigma)/N)I$ with intensity $\alpha = (N-M)/N$ guarantees that all eigenvalues remain bounded away from zero. Clamping eigenvalues to $\varepsilon = 10^{-3}$ via PSD projection ensures robust convergence across iterations.

**2. Greedy Entropy Maximization: Equivalence to pivoted Cholesky and spectral residual diagnostics**

The joint entropy objective $f_1(\mathcal{A}) = H(X_{\mathcal{A}}) = \frac{1}{2} \log \det(2\pi e \Sigma_{\mathcal{A}\mathcal{A}})$ seeks benchmarks with maximal joint dispersion. By the chain rule of differential entropy, the marginal gain of selecting benchmark $j$ given current subset $\mathcal{A}$ is:
$$\Delta(j \mid \mathcal{A}) = H(X_j \mid X_{\mathcal{A}}) = \frac{1}{2} \log(2\pi e \, d_j)$$
where $d_j = \sigma^2_{j \mid \mathcal{A}}$ represents the residual variance of benchmark $j$ conditioned on $\mathcal{A}$. Because the logarithm is monotonic, greedy selection picks $j^* = \operatorname{argmax}_{j \notin \mathcal{A}} d_j$.

Algebraically, this greedy process is mathematically identical to pivoted Cholesky decomposition of $\Sigma$. Maintaining residual diagonal elements $d_j \leftarrow d_j - \ell_{j, t}^2$ and Cholesky column entries $\ell_{j, t}$ enables the algorithm to run in $O(k^2 N)$ time. Furthermore, shifting the objective by a modular term $H_c(X_{\mathcal{A}}) = H(X_{\mathcal{A}}) + c|\mathcal{A}|$ to guarantee non-negative marginals yields a provable $(1 - 1/e) \approx 0.632$ approximation guarantee, while the total residual variance directly matches the pivoted Cholesky residual trace $\operatorname{tr}(\Sigma_{\bar{\mathcal{A}} \mid \mathcal{A}}) = \operatorname{tr}(\Sigma - L_k L_k^\top)$, tightly bounded by the unconstrained PCA eigenvalue tail $\sum_{j > k} \lambda_j$.

**3. Greedy Mutual Information Maximization: Eliminating the surrogate gap via complement precision refactorization**

While entropy optimization enjoys strong submodular guarantees, it prioritizes mutual diversity among chosen benchmarks, frequently selecting high-variance isolated "outlier" subjects (such as abstract algebra). In contrast, mutual information $f_2(\mathcal{A}) = I(X_{\mathcal{A}}; X_{\bar{\mathcal{A}}}) = \frac{1}{2} [\log\det \Sigma_{\mathcal{A}\mathcal{A}} + \log\det \Sigma_{\bar{\mathcal{A}}\bar{\mathcal{A}}} - \log\det \Sigma_{\mathcal{V}\mathcal{V}}]$ directly optimizes predictive power over unselected benchmarks. Its marginal gain expands to:
$$\Delta(v \mid \mathcal{A}) = \frac{1}{2} \left[ \log \sigma^2_{v \mid \mathcal{A}} - \log \sigma^2_{v \mid \bar{\mathcal{A}}_v} \right] = \frac{1}{2} \left[ \log d_v + \log P_{vv} \right]$$
where $P_{vv} = [(\Sigma_{\bar{\mathcal{A}}, \bar{\mathcal{A}}})^{-1}]_{vv}$ is the diagonal entry of the complement precision matrix. The first term ($\log d_v$) rewards diversity from the selected set, while the second term ($\log P_{vv}$) directly rewards strong predictive coupling with the unselected complement.

Because the complement set shrinks at each step, updating $P$ via rank-one downdating incurs severe numerical instability when $P_{jj}$ is small, causing rapid accumulation of roundoff errors. The authors discard unstable $O(k N^2)$ downdating in favor of computing a fresh Cholesky factorization of the complement block $L_{\bar{\mathcal{A}}} L_{\bar{\mathcal{A}}}^\top = \Sigma_{\bar{\mathcal{A}}, \bar{\mathcal{A}}}$ at each step. Solving $P_{vv} = \|(L_{\bar{\mathcal{A}}}^{-1})_{:, v}\|^2$ via triangular back-substitution requires $O(k N^3)$ time, which executes in less than one second for hundreds of benchmarks and completely eliminates numerical drift, stabilizing greedy MI selection on complex empirical datasets.

### Loss & Training
The framework operates as a non-parametric statistical inference pipeline, requiring no gradient-based model training:
- **Z-score standardization**: All benchmark columns are standardized to zero mean and unit variance based on training data prior to covariance estimation, preventing high-variance metrics from skewing the log-determinant.
- **Regularized conditional inference**: Missing benchmark scores for validation models are imputed via Gaussian conditional expectation $\mathbb{E}[B_{i\bar{\mathcal{A}}} \mid B_{i\mathcal{A}}] = \boldsymbol{\mu}_{\bar{\mathcal{A}}} + \Sigma_{\bar{\mathcal{A}}\mathcal{A}} (\Sigma_{\mathcal{A}\mathcal{A}} + 10^{-2} I)^{-1} (B_{i\mathcal{A}} - \boldsymbol{\mu}_{\mathcal{A}})$, incorporating a $10^{-2} I$ ridge term to ensure numerical conditioning. Imputed values are clipped to $[-10, 10]$ in standardized space to suppress outliers.
- **Budget-constrained selection**: When evaluation costs $c_j$ vary, the framework adopts Krause & Guestrin's modified greedy rule, evaluating the marginal benefit-cost ratio $\Delta_c(j \mid \mathcal{A}) / c_j$ alongside the best single-benchmark candidate to guarantee a $\frac{1}{2}(1 - 1/e)$ approximation factor under knapsack budget constraints.

## Key Experimental Results

### Main Results
Experiments were conducted across three curated benchmark matrices: **MMLU** (5,452 models × 57 subjects, fully observed), **MTEB** (263 models × 56 tasks, 22.7% missing), and **Merged** (118 models × 114 heterogeneous benchmarks, 68.9% missing). Under a 10-fold cross-validation protocol (10% holdout), imputation performance is evaluated using standardized coefficient of determination $R^2$ (predicting zero corresponds to predicting the benchmark training mean):

| Dataset | Total Benchmarks | Missing Rate | Selection Objective | $k=1$ Imputation $R^2$ | $k=5$ Imputation $R^2$ | $k=10$ Imputation $R^2$ | $k=15$ Imputation $R^2$ | Empirical Behavior & Characteristics |
|---|---|---|---|---|---|---|---|---|
| **MMLU** | 57 subjects | 0.0% | **Greedy MI** | **0.83** | **0.91** | **0.93** | 0.95 | Superior at small $k$; consistently selects central hub subjects |
| MMLU | 57 subjects | 0.0% | Greedy Entropy | 0.65 | 0.89 | 0.92 | **0.95** | Selects high-variance outliers; overtakes MI at larger $k$ |
| MMLU | 57 subjects | 0.0% | Random Selection | 0.62 | 0.89 | 0.91 | 0.94 | Strong competitive baseline due to extreme MMLU redundancy |
| **MTEB** | 56 tasks | 22.7% | **Greedy MI** | **0.42** | **0.76** | 0.81 | 0.85 | Leads entropy by ~10 $R^2$ points for $k \le 3$ |
| MTEB | 56 tasks | 22.7% | Greedy Entropy | 0.31 | 0.72 | **0.82** | **0.86** | Multi-dimensional task structure favors entropy diversity at $k \ge 10$ |
| MTEB | 56 tasks | 22.7% | Random Selection | 0.32 | 0.76 | 0.81 | 0.85 | Competitive in $R^2$, but inferior in residual variance |
| **Merged** | 114 benchmarks | 68.9% | **Greedy MI** | **0.18** | **0.51** | **0.56** | **0.59** | Consistently outperforms entropy across all subset sizes |
| Merged | 114 benchmarks | 68.9% | Greedy Entropy | 0.12 | 0.35 | 0.48 | 0.55 | Degraded by noisy, uncoupled high-variance coordinates |
| Merged | 114 benchmarks | 68.9% | Random Selection | 0.15 | 0.53 | 0.55 | 0.57 | High sparsity leads to noisy greedy ranking |

### Ablation Study

**1. Nonlinear Tabular In-Context Imputation (TabImpute V2) vs. Gaussian Conditional Mean (10-fold CV, $k=5$ $R^2$)**

| Dataset | Entropy + Gaussian Imputation | Entropy + TabImpute V2 | MI + Gaussian Imputation | MI + TabImpute V2 | Mechanism Analysis & Findings |
|---|---|---|---|---|---|
| **MMLU** | 0.89 | 0.37 | **0.91** | **0.61** | Adapted Gaussian linear predictor vastly outperforms zero-shot transformer; MI hub selection boosts TabImpute by 24 points over entropy |
| **MTEB** | 0.72 | 0.30 | **0.76** | **0.33** | Zero-shot in-context learning struggles without explicit dataset covariance estimation |
| **Merged** | 0.35 | 0.03 | **0.51** | **0.03** | Severe sparsity collapses TabImpute ($R^2 \approx 0$); Gaussian EM imputation remains resilient |
| **BenchPress** | **0.21** | 0.06 | -0.11 | 0.04 | Ultra-sparse ill-conditioned matrix degrades MI precision inversion; linear entropy is more stable |

**2. Score Space Normalization: Raw Linear Score vs. Logit-Space Transformation (Greedy MI, $k=5$)**

| Benchmark Matrix | Raw Score Imputation $R^2$ | Logit-Transformed Imputation $R^2$ | Explanation & Mechanism |
|---|---|---|---|
| **MMLU** | **0.91** | **0.91** | Identical performance on dense, well-behaved accuracy metrics |
| **MTEB** | **0.76** | 0.72 | Logit stretches distribution tails, expanding effective spectral rank from $k=6$ to $k=8$ |
| **Merged** | **0.51** | 0.39 | Heterogeneous scores (win-rates, lengths, ratings) lack a true $[0, 1]$ bound; logit amplifies boundary noise |
| **BenchPress** | **-0.11** | -0.22 | Capping predictions at training maximum penalizes stronger held-out models |

### Key Findings
- **The Surrogate Gap confirmed**: Greedy entropy achieves strictly lower residual variance across all subset sizes, perfectly adhering to pivoted Cholesky bounds. However, at small subsets ($k \le 5$), greedy MI achieves significantly higher imputation $R^2$. Entropy optimizes diversity within the selected set, whereas MI rewards benchmarks that possess strong statistical coupling ($\log P_{jj}$) with the unselected complement.
- **Hub vs. Outlier benchmark selection dynamics**: Across all 10 folds on MMLU, MI invariably selects `miscellaneous` as its first pick (a high-connectivity hub subject correlating broadly with general knowledge), followed by elementary math and psychology. In contrast, entropy selects niche, high-variance subjects such as `abstract_algebra`.
- **Gaussian robustness under formal normality rejection**: Per-benchmark Shapiro-Wilk tests and Mardia multivariate skewness/kurtosis tests decisively reject Gaussianity across all datasets ($p < 0.001$, driven by bounded and discrete scores). Nonetheless, because Gaussian conditional expectation represents the minimum-variance linear unbiased predictor (MVLUE) under any distribution, imputation $R^2$ remains consistently high ($\ge 0.90$).

## Highlights & Insights
- **Grounding LLM evaluation in Gaussian submodular optimization**: Elegantly maps Guestrin's spatial sensor placement to benchmark suite reduction, providing theoretical approximation bounds for an otherwise heuristic field.
- **Complement refactorization over unstable downdates**: Bypasses the numerical instability of $O(k N^2)$ precision downdates by executing a fresh Cholesky factorization of the complement block at each step, ensuring stable selection at negligible computational cost ($O(k N^3) \le 1$ s).
- **Benchmark-model duality**: Transposing the evaluation matrix allows the same submodular framework to select minimal sets of reference models that characterize new benchmarks without testing full model zoos.

## Limitations & Future Work
- **Vulnerability to benchmark-specific overfitting and contamination**: Imputation relies on historical correlation structures. If a model specifically overfits or trains on benchmark-adjacent data for the 5 selected benchmarks, the empirical covariance manifold breaks, leading to systematic score inflation.
- **Boundary effects and discrete saturation**: While logit transforms proved counterproductive, discrete $0/1$ pass rates or extreme reasoning benchmarks (e.g., SWE-bench, MATH Level 5) can produce out-of-bounds linear predictions. Future extensions could incorporate copula-based marginal models.
- **Non-substitutability of safety and alignment axes**: Statistical redundancy does not imply operational redundancy. Critical safety benchmarks (e.g., toxicity, jailbreak refusal) must be preserved regardless of correlation, motivating constrained submodular maximization with mandatory inclusions.

## Related Work & Insights
- **vs. tinyBenchmarks (Polo et al., ICML 2024)**: tinyBenchmarks selects representative test instances within individual benchmarks; this work operates at the macro level to select entire benchmark suites. The two paradigms are orthogonal and hierarchically composable.
- **vs. Sloth (Polo et al., NeurIPS 2025)**: Sloth trains deep latent skill representations across benchmark families; this work achieves comparable imputation accuracy via closed-form Gaussian information theory without deep parameter fitting.
- **vs. BenchPress (2026)**: BenchPress interpolates missing scores using logit ridge regression and SVD over all available data; this paper is prescriptive, identifying which benchmarks to evaluate prospectively, and proves that linear space outperforms logit transformations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering application of Gaussian submodular optimization and sensor placement to LLM benchmark reduction]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive 10-fold CV across 10 leaderboards, rigorous ablations on nonlinear TabImpute and logit transforms]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical exposition, elegant algorithm formulation, and comprehensive diagnostic analysis]
- Value: ⭐⭐⭐⭐⭐ [Immediately actionable for LLM evaluation teams facing exponential compute scaling, with open-source implementation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Select Smarter, Not More: Prompt-Aware Evaluation Scheduling with Submodular Guarantees](https://en.papernotes.org/NeurIPS2026/optimization/select_smarter_not_more_prompt-aware_evaluation_scheduling_with_submodular_guara/)
- [\[NeurIPS 2026\] Hypernetworks for Dynamic Feature Selection](https://en.papernotes.org/NeurIPS2026/optimization/hypernetworks_for_dynamic_feature_selection/)
- [\[NeurIPS 2026\] Greedy Alignment Principle for Optimizer Selection](https://en.papernotes.org/NeurIPS2026/optimization/greedy_alignment_principle_for_optimizer_selection/)
- [\[NeurIPS 2026\] Curvature Beyond Positivity: Greedy Guarantees for Arbitrary Submodular Functions](https://en.papernotes.org/NeurIPS2026/optimization/curvature_beyond_positivity_greedy_guarantees_for_arbitrary_submodular_functions/)
- [\[ICLR 2026\] HeuriGym: An Agentic Benchmark for LLM-Crafted Heuristics in Combinatorial Optimization](../../ICLR2026/optimization/heurigym_an_agentic_benchmark_for_llm-crafted_heuristics_in_combinatorial_optimi.md)

</div>

<!-- RELATED:END -->
