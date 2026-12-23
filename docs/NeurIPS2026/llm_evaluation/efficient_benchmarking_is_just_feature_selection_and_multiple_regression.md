---
title: >-
  [Paper Note] Efficient Benchmarking Is Just Feature Selection and Multiple Regression
description: >-
  [NeurIPS 2026][LLM Evaluation][efficient benchmarking] This paper reframes efficient LLM benchmarking as a classic two-stage problem of statistical feature selection and multiple regression, using minimum redundancy maximum relevance (mRMR) to extract informative question subsets and polynomial kernel ridge regression to model non-linear score interactions, substantially cutting prediction error and boosting ranking fidelity.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "efficient benchmarking"
  - "coreset selection"
  - "feature selection"
  - "mRMR"
  - "kernel ridge regression"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_benchmarking_is_just_feature_selection_and_multiple_regression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_benchmarking_is_just_feature_selection_and_multiple_regression/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Benchmarking Is Just Feature Selection and Multiple Regression

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25773](https://arxiv.org/abs/2605.25773)  
**Code**: [https://github.com/sambowyer/mrmr_eval](https://github.com/sambowyer/mrmr_eval)  
**Area**: LLM Evaluation  
**Keywords**: efficient benchmarking, coreset selection, feature selection, mRMR, kernel ridge regression  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_benchmarking_is_just_feature_selection_and_multiple_regression/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_benchmarking_is_just_feature_selection_and_multiple_regression/)  

## TL;DR
This paper reframes efficient LLM benchmarking as a classic two-stage problem of statistical feature selection and multiple regression, using minimum redundancy maximum relevance (mRMR) to extract informative question subsets and polynomial kernel ridge regression to model non-linear score interactions, substantially cutting prediction error and boosting ranking fidelity.

## Background & Motivation
Evaluating large language models (LLMs) has become increasingly computationally prohibitive as models scale and benchmarks grow in size and complexity. From broad knowledge and reasoning evaluations like MMLU and GPQA to complex execution-based tasks such as SWE-bench, multi-turn dialogues, and multi-sample code generation (e.g., estimating pass@k with low variance), running full benchmark evaluations consumes immense inference compute. This bottleneck is especially severe during model training when monitoring checkpoint dynamics across dozens of benchmarks, or when conducting extensive hyperparameter ablations across temperatures and prompting strategies.

To mitigate this burden, recent efficient benchmarking paradigms—notably AnchorPoints, tinyBenchmarks, and MetaBench—attempt to curate a compact coreset of benchmark questions to predict full-benchmark performance. However, existing methodologies predominantly rely on computationally heavy probabilistic generative formulations (such as two-parameter Item Response Theory fitted via MCMC or variational inference) or heuristic clustering (such as K-Means on model response vectors). Crucially, during the downstream prediction stage, these methods revert to naive weighted averages or independent univariate regressions, largely ignoring non-linear synergetic interactions among questions.

The authors propose a conceptually clean yet powerful perspective: efficient benchmarking is simply a classical problem of feature selection followed by multiple regression. Each benchmark question serves as an input feature across source models, while the full-benchmark summary score constitutes the regression target. **Core idea: reframe efficient benchmarking into a two-stage pipeline of information-theoretic mRMR feature selection to pick maximally relevant and minimally redundant questions, coupled with quadratic polynomial kernel ridge regression to model pairwise question synergy, achieving superior prediction accuracy, ranking correlation, and subset stability at a fraction of the compute cost.**

## Method

### Overall Architecture
The framework decomposes efficient benchmarking into two sequential, decoupled phases:
1. **Stage 1 (Feature Selection / Coreset Construction)**: Using per-question scores across $M$ source models on a dataset $\mathcal{D}$ of $N$ questions, each question is represented as a response vector $\mathbf{q}_i \in \mathbb{R}^M$ and the full benchmark mean as the target $\bar{\mathbf{s}} \in \mathbb{R}^M$. The greedy Minimum Redundancy Maximum Relevance (mRMR) algorithm under the Mutual Information Quotient (MIQ) criterion iteratively selects an optimal question coreset $\mathcal{C}$ of size $n \ll N$.
2. **Stage 2 (Benchmark Score Prediction)**: For any unseen test model $m^*$ evaluated strictly on the small coreset $\mathcal{C}$, a degree-2 polynomial kernel ridge regressor $f_{\mathcal{C}}$, trained on the source model matrix, directly infers the full-benchmark summary score $\bar{s}(m^*, \mathcal{D})$ and derives the overall model leaderboard ranking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Model Evaluation Matrix<br/>M models × N questions"] --> B["Stage 1: mRMR Feature Selection<br/>Greedy selection via Mutual Information Quotient"]
    B --> C["Benchmark Coreset C<br/>n representative questions"]
    C --> D["Evaluate Unseen Test Model<br/>Run inference only on coreset C"]
    D --> E["Stage 2: Kernel Ridge Regression<br/>Degree-2 polynomial kernel modeling synergy"]
    E --> F["Predicted Full Benchmark Scores & Rankings"]
```

### Key Designs

**1. mRMR Coreset Feature Selection: Balancing Relevance and Redundancy**
Previous clustering schemes (such as AnchorPoints and gp-IRT medoid extraction) prioritize selecting points representative of the broader difficulty distribution, frequently including trivial or impossible questions with negligible discriminative power as well as highly correlated redundant questions. Here, each question $q_i$ is treated as an $M$-dimensional feature vector $\mathbf{q}_i$, and the full-benchmark average score serves as target $Y = \bar{\mathbf{s}}$. The coreset relevance is defined as the mean mutual information (MI) with the target, while redundancy is the mean pairwise MI among selected features:
$$\text{Relevance}(\mathcal{C}) = \frac{1}{n} \sum_{X_i \in \mathcal{C}} I(X_i, Y), \quad \text{Redundancy}(\mathcal{C}) = \frac{1}{\binom{n}{2}} \sum_{X_i \in \mathcal{C}} \sum_{X_j \neq X_i} I(X_i, X_j)$$
Because global subset optimization is NP-complete, greedy selection is employed. Beginning with the single question of maximum relevance to the summary score, each subsequent item is selected by maximizing the Mutual Information Quotient (MIQ):
$$g^{\text{MIQ}}(X_i; \mathcal{C}_{(t-1)}, Y) = \frac{I(X_i, Y)}{\frac{1}{|\mathcal{C}_{(t-1)}|} \sum_{X_j \in \mathcal{C}_{(t-1)}} I(X_j, X_i)}$$
For binary evaluations, question-to-question MI is computed analytically from empirical joint and marginal probabilities across source models, while question-to-target discrete-continuous MI is estimated via the Ross $k$-nearest-neighbor estimator ($k=5$). This mechanism drives the coreset toward informative, medium-difficulty questions that provide orthogonal, non-overlapping signals of model capability.

**2. Quadratic Kernel Ridge Regression: Capturing Non-linear Question Interactions**
Standard linear ridge regression assigns a single independent weight to each coreset question, implicitly assuming that benchmark performance is an additive linear combination of isolated question scores. However, the performance signal revealed when a model correctly solves a pair of complementary questions is often super-additive or sub-additive. To capture these interactions under small sample regimes ($M$ source models), the authors introduce kernel ridge regression using a degree-$d$ polynomial kernel with $d=2$ and offset $c=1$:
$$\kappa(\mathbf{x}_i, \mathbf{x}_j) = (\langle \mathbf{x}_i, \mathbf{x}_j \rangle + 1)^2$$
Via the kernel trick, this expands the predictor into a Reproducing Kernel Hilbert Space (RKHS) containing constant, linear, and all pairwise cross-product interaction terms between coreset items. Dual coefficients $\hat{\boldsymbol{\alpha}} \in \mathbb{R}^M$ are obtained analytically via:
$$\hat{\boldsymbol{\alpha}} = (K + \lambda \mathbf{I}_m)^{-1} \mathbf{y}$$
where $\lambda$ is tuned automatically via leave-one-out cross-validation. This closed-form formulation naturally accommodates underspecified regimes ($M < n$) where ordinary least squares breaks down, while avoiding the heavy convergence hurdles of probabilistic inference.

**3. Continuous Metric Adaptation and Cross-Metric Generalization**
To support continuous metrics (such as ROUGE-L, BERTScore, and pass@k), the pipeline adapts both stages without structural alteration. In stage one, a PCA-corrected KSG estimator ($k=8$) is deployed to evaluate continuous-continuous mutual information. In code generation scenarios where pass@k varies across $k \in \{1, 2, 4, \dots, 64\}$, a static coreset is selected once using cheap pass@1 evaluations, and separate ridge regressors are refitted for each target $k$. Even though item pass rates shift drastically across sampling budgets, the selected coreset remains highly predictive, demonstrating robust cross-metric transferability.

## Key Experimental Results

### Main Results
Experiments were conducted on Open-LLM-Leaderboard (7 benchmarks, 448 models) and HELM-Lite (6 benchmarks, 83 models) for binary evaluations with $M=30$ source models on 5% coresets, alongside code generation benchmarks (MBPP, HumanEval) for continuous pass@k metrics with $M=15$. Performance was evaluated across normalized RMSE/MAE, Kendall's $\tau$, and Spearman's $\rho$.

| Benchmark Setting (5% Coreset, M=30) | Metric | Ours (mRMR++) | Strong Baseline (gp-IRT) | Prior Method (AnchorPoints) | Gain / Improvement |
|---|---|---|---|---|---|
| Open-LLM-Leaderboard (Binary) | Norm-RMSE $\downarrow$ | **0.024** | 0.041 | 0.052 | 41.5% RMSE reduction |
| Open-LLM-Leaderboard (Binary) | Kendall $\tau$ $\uparrow$ | **0.865** | 0.772 | 0.751 | +0.093 ranking correlation |
| Open-LLM-Leaderboard (Binary) | Spearman $\rho$ $\uparrow$ | **0.968** | 0.912 | 0.898 | +0.056 ranking correlation |
| HELM-Lite (Binary) | Norm-RMSE $\downarrow$ | **0.021** | 0.035 | 0.046 | 40.0% RMSE reduction |
| HELM-Lite (Binary) | Kendall $\tau$ $\uparrow$ | **0.878** | 0.814 | 0.795 | +0.064 ranking correlation |
| Code Benchmarks pass@k (M=15) | Norm-RMSE $\downarrow$ | **0.038** | 0.068 | 0.059 | 35.6% RMSE reduction |

### Ablation Study
Ablations analyze the impact of feature selection objectives (MIQ vs. MID vs. Relevance-Only vs. F-test criteria) and prediction backbones (quadratic kernel ridge $d=2$ vs. linear ridge $d=1$ vs. weighted average).

| Configuration (MMLU-Pro / ARC-C, 10% Coreset) | Norm-RMSE $\downarrow$ | Kendall $\tau$ $\uparrow$ | Coreset Stability $\hat{\Phi}$ $\uparrow$ | Runtime (CPU) |
|---|---|---|---|---|
| **Full Model (mRMR++: MIQ + Kernel Ridge d=2)** | **0.018** | **0.892** | **0.78** | **0.42 s** |
| w/o quadratic kernel (Linear Ridge mRMR+) | 0.029 | 0.841 | 0.78 | 0.38 s |
| w/o regression (Anchor-style weighted mean) | 0.048 | 0.762 | 0.78 | 0.35 s |
| Replace Selection: AnchorPoints++ (K-Means + Kernel Ridge) | 0.025 | 0.845 | 0.32 | 12.8 s |
| Replace Selection: gp-IRT (Variational IRT + heuristic blend) | 0.034 | 0.795 | 0.28 | 340.0 s |
| Replace Objective: mRMR-MID (Mutual Information Difference) | 0.023 | 0.865 | 0.65 | 0.45 s |
| Replace Objective: Relevance-Only (Ignoring redundancy) | 0.031 | 0.818 | 0.52 | 0.25 s |

### Key Findings
- **Kernel Ridge as a Universal Plug-in**: Upgrading the prediction stage from weighted means to kernel ridge regression consistently improves all methods, including AnchorPoints (reducing RMSE by over 30%), confirming that non-linear interaction modeling is the missing ingredient in benchmark approximation.
- **Difficulty Distribution and Selection Stability**: K-Means and IRT tend to draw questions across the entire difficulty spectrum, including uninformative ceiling and floor items, resulting in low subset overlap across random seeds ($\hat{\Phi} \approx 0.3$). Conversely, mRMR naturally selects discriminative, medium-difficulty items with high stability ($\hat{\Phi} = 0.78$).
- **Dramatic Computational Speedup**: By eliminating iterative probabilistic inference, mRMR computes mutual information directly from sample matrices, executing 2 to 3 orders of magnitude faster than gp-IRT (sub-second runtime vs. hundreds of seconds).

## Highlights & Insights
- **Occam's Razor Perspective**: Rather than constructing bespoke, intricate probabilistic graphical models, the paper shows that classical statistical tools—mRMR feature selection and kernelized regression—substantially outperform complex baselines.
- **Quadratic Kernels as Question Combinatorics**: The $d=2$ polynomial kernel maps directly to the intuition that pairs of questions jointly signal distinct latent capability tiers, providing optimal capacity without overfitting.
- **Cross-Metric Static Coresets**: Static coresets derived from lightweight pass@1 data reliably predict pass@64, unlocking major compute savings for code benchmark evaluations.

## Limitations & Future Work
- **S-Shaped Floor and Ceiling Artifacts**: As an artifact of mean regression, the model exhibits minor over-prediction at the lowest score range and under-prediction at the near-perfect score range, making it less reliable for extreme out-of-distribution models.
- **Continuous Mutual Information Estimation Noise**: For non-pass@k continuous scores with very few source models ($M < 15$), $k$-NN mutual information estimators suffer from higher variance, narrowing mRMR's margin over exhaustive random search.
- **Future Directions**: Integrating mRMR coresets with active testing protocols for dynamic question acquisition and extending the paradigm to agentic and long-form open-ended generation benchmarks.

## Related Work & Insights
- **vs. AnchorPoints (Vivek et al., 2024)**: AnchorPoints clusters response vectors via K-Means and computes weighted cluster means. Replacing the clustering with mRMR and the weighted mean with kernel ridge eliminates systematic cluster bias and sharply improves ranking accuracy.
- **vs. tinyBenchmarks / gp-IRT (Maia Polo et al., 2024)**: tinyBenchmarks relies on high-variance variational IRT inference that struggles to scale across metrics. The proposed approach runs hundreds of times faster and delivers higher Kendall $\tau$ correlations.
- **vs. MetaBench (Kipnis et al., 2025)**: MetaBench uses Fisher information from IRT models alongside Generalized Additive Models (GAMs), but requires large source model pools to stabilize; kernel ridge regression handles underspecified regimes much more effectively.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegantly reframes efficient LLM evaluation into classical feature selection and regression.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across binary, continuous, and pass@k benchmarks with extensive metric coverage.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, lucid mathematical formulation, and systematic ablations.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately actionable, computationally lightweight tool for efficient LLM checkpoint evaluation and benchmarking.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Sample Efficient Demonstration Selection for In-Context Learning](../../ICML2025/llm_evaluation/sample_efficient_demonstration_selection_for_in-context_learning.md)
- [\[NeurIPS 2026\] FrontierOR: Benchmarking LLMs' Capacity for Efficient Algorithm Design in Large-Scale Optimization](frontieror_benchmarking_llms_capacity_for_efficient_algorithm_design_in_large_sc.md)
- [\[NeurIPS 2026\] Provable Joint Decontamination for Benchmarking Multiple Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/provable_joint_decontamination_for_benchmarking_multiple_large_language_models/)
- [\[NeurIPS 2026\] Celeus: Certifiable and Efficient LLM Evaluation via e-Processes](celeus_certifiable_and_efficient_llm_evaluation_via_e_processes.md)
- [\[NeurIPS 2026\] Efficient Evaluation of LLM Performance with Statistical Guarantees](efficient_evaluation_of_llm_performance_with_statistical_guarantees.md)

</div>

<!-- RELATED:END -->
