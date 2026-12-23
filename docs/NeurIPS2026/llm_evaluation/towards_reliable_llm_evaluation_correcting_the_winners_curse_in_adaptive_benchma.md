---
title: >-
  [Paper Note] Towards Reliable LLM Evaluation: Correcting the Winner's Curse in Adaptive Benchmarking
description: >-
  [NeurIPS 2026][LLM Evaluation][Adaptive Benchmarking] Addressing the "winner's curse" and optimistic evaluation bias in adaptive prompt and program search, SIREN introduces a rigorous reporting protocol that freezes candidate shortlists, decouples splitwise selection from held-out evaluation, and deploys an item-level Gaussian multiplier bootstrap to perform unbiased estimation and simultaneous confidence interval inference over finite tuning budgets.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "Adaptive Benchmarking"
  - "Winner's Curse"
  - "Statistical Inference"
  - "Repeated Splits"
  - "Multiplier Bootstrap"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benchma/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benchma/) for clean math rendering, diagrams, and cross-venue search.

# Towards Reliable LLM Evaluation: Correcting the Winner's Curse in Adaptive Benchmarking

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05973](https://arxiv.org/abs/2605.05973)  
**Code**: [https://github.com/jznmsl/siren](https://github.com/jznmsl/siren)  
**Area**: LLM Evaluation  
**Keywords**: Adaptive Benchmarking, Winner's Curse, Statistical Inference, Repeated Splits, Multiplier Bootstrap  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benchma/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benchma/)  

## TL;DR
Addressing the "winner's curse" and optimistic evaluation bias in adaptive prompt and program search, SIREN introduces a rigorous reporting protocol that freezes candidate shortlists, decouples splitwise selection from held-out evaluation, and deploys an item-level Gaussian multiplier bootstrap to perform unbiased estimation and simultaneous confidence interval inference over finite tuning budgets.

## Background & Motivation
As the capabilities of Large Language Models (LLMs) continue to advance, the validity and stability of evaluation protocols have become paramount. In conventional fixed-system benchmarking, minor variations in prompt templates can unpredictably shift absolute scores and relative model rankings. To tackle this, a growing paradigm embraces "adaptive benchmarking"—such as prompt optimizers like DSPy, OPRO, and evolutionary search algorithms—which iteratively optimize instructions, few-shot demonstrations, or program parameters on a development set under explicit evaluation/token budgets. In such setups, benchmark items are no longer purely passive measurement instruments; they become an integral part of the search and selection loop.

This dual use of benchmark items creates an acute ambiguity regarding the true estimand. Standard reporting practices routinely adopt an ex-post winner reporting strategy, presenting the performance of whichever configuration happened to achieve the highest empirical score on the observed development items. However, the operational question that matters for real-world deployment is fundamentally different: if one repeats the same budget-$B$ tune-then-deploy pipeline on new data, what average fresh-data performance should one expect? Because the empirical maximum capitalizes on sample-specific positive noise, reporting the score of the ex-post winning artifact on the tuning data invariably suffers from the statistical "winner's curse," producing systemic optimism and potentially distorting downstream model selection and budget allocation.

This work reframes the evaluation target from the ex-post winning artifact to the expected procedure-level performance curve indexed by tuning budget, decoupling data-dependent selection noise from generalization scoring. **Core idea: We propose the SIREN reporting protocol, which freezes the post-search shortlist of candidate artifacts, evaluates them via repeated splits into selection-scoring and held-out subsets with smooth stabilized weighting, and applies an item-level Gaussian multiplier bootstrap to construct simultaneous confidence intervals and unbiased procedure comparisons across tuning budgets without rerunning upstream search.**

## Method

### Overall Architecture
SIREN (Selection-aware Inference for Repeated-split EvaluatioN) serves as a principled post-search reporting layer. Given a budget-constrained upstream tuning phase that produces a fixed candidate shortlist $\mathcal{A}_j(B)=\{a_{j,B,1}, \dots, a_{j,B,K_{j,B}}\}$ for system $j$ and budget $B$, SIREN utilizes a disjoint evaluation benchmark $W_1, \dots, W_M \sim P$. Across $R$ repeated splits, SIREN computes splitwise selection weights and held-out evaluations, aggregates them into a procedure-level point estimate $\widetilde{\theta}_{j,R}(B)$, and quantifies joint uncertainty via an item-level Gaussian multiplier bootstrap.

The overall inference workflow cleanly separates into two layers: the first layer performs repeated splitting on an independent benchmark pool to compute splitwise selection scores, evaluate held-out items, and aggregate them via smooth weighting into a point estimate; the second layer employs an item-level linear expansion to enable simultaneous multiplier resampling, quantifying uncertainty while preserving dependencies across budgets and systems.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Upstream Tuning Completed<br/>Freeze Candidate Shortlist"] --> B["Benchmark Pool Repeated Splits<br/>D_score & E_heldout Disjoint Partition"]
    B --> C["Smooth Stabilized Selection<br/>Softmax Mapping to Weights"]
    C --> D["Held-Out Splitwise Evaluation & Aggregation<br/>Eliminating Winner Bias"]
    D --> E["Item-Level Linear Expansion<br/>Held-Out Noise + Selection Perturbation"]
    E --> F["Joint Gaussian Multiplier Bootstrap<br/>Simultaneous CIs & Budget Contrasts"]
```

### Key Designs

**1. Repeated Splits and Stabilized Selection: Decoupling Selection Evidence from Evaluation**
Conventional benchmarking either reuses the entire evaluation pool to select and score the empirical winner (incurring severe optimistic bias) or performs a single-split holdout (suffering from high variance and partition sensitivity). SIREN executes $R$ independent, disjoint partitions of the evaluation pool into a scoring fold $D_r^{\mathrm{score}}$ (fraction $\rho_{\mathrm{score}}$) and a held-out fold $E_r$. The scoring fold computes raw candidate score vectors $\widehat{S}_{r,j}(B)$, while the held-out fold provides independent evaluation scores $\widehat{T}_{r,j}(B)$.

To eliminate the non-regularity and zero-derivative failure of hard argmax selection under near-tie conditions, SIREN employs a smooth, stabilized selector $g_{j,B}$ (such as temperature-scaled softmax):
$$\widehat{q}_{r,j}(B) = g_{j,B}\big(\widehat{S}_{r,j}(B)\big) = \mathrm{softmax}\big(\widehat{S}_{r,j}(B) / \tau\big)$$
The split-level held-out weighted score is computed as $\widehat{Y}_{r,j}(B) = \widehat{q}_{r,j}(B)^\top \widehat{T}_{r,j}(B)$. The final point estimator aggregates across splits: $\widetilde{\theta}_{j,R}(B) = \sum_{r=1}^R \omega_r \widehat{Y}_{r,j}(B)$ (typically with uniform weights $\omega_r = 1/R$). This formulation preserves data-driven artifact selection while breaking the noise-selection coupling inherent in winner reporting.

**2. Item-Level First-Order Linearization: Capturing Selection-Layer Perturbation Effects**
To establish asymptotic normality for $\widetilde{\theta}_{j,R}(B)$, SIREN proves that under a fixed-shortlist and smooth-selector regime, the joint scaled error admits an item-level first-order linear expansion over individual benchmark instances $W_i$:
$$\sqrt{M}\big(\widetilde{\theta}_{j,R}(B) - \theta_{j,M}^{\mathrm{RS}\mid\mathcal{G}}(B)\big) = \frac{1}{\sqrt{M}} \sum_{i=1}^M \psi_{i,j,B,M} + o_p(1)$$
Here, the total influence contribution of item $W_i$ decomposes into two explicit terms:
$$\psi_{i,j,B,M} = \sum_{r=1}^R \omega_r \Big[ q_{r,j,M}(B)^\top \Gamma^{T}_{i,r,j,M}(B) + t_{r,j,M}(B)^\top D g_{j,B}\big(s_{r,j,M}(B)\big) \Gamma^{S}_{i,r,j,M}(B) \Big]$$
The first term accounts for the direct held-out evaluation perturbation of item $i$, while the second term captures the first-order selection perturbation: when item $i$ falls into the scoring fold, it shifts the selection scores and alters the deployment weights through the Jacobian $D g_{j,B}$. Classical post-selection reports and naive Wald intervals completely omit this second term, severely underestimating uncertainty.

**3. Joint Gaussian Multiplier Bootstrap: Rerun-Free Inference over the Budget Grid**
Because cross-budget and cross-system evaluations share the exact same evaluation items $W_1, \dots, W_M$, non-trivial statistical dependencies exist across the evaluation grid. SIREN constructs the empirical item-level contribution vector $\widehat{\boldsymbol{\Psi}}_{i,M} = \{\widehat{\psi}_{i,j,B,M}\}_{j\le N, B\in\mathcal{B}}$ and samples independent Gaussian multipliers $\zeta_i \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ per item to form the joint process:
$$\widehat{\mathbf{G}}_M^* = \frac{1}{\sqrt{M}} \sum_{i=1}^M \zeta_i \big( \widehat{\boldsymbol{\Psi}}_{i,M} - \bar{\widehat{\boldsymbol{\Psi}}}_M \big)$$
By randomly perturbing item-level influences rather than rerunning upstream LLM tuning, this approach executes in milliseconds. Using the extreme quantile of $\max_{j, B} |\widehat{G}_{j,B}^*|$, SIREN simultaneously constructs valid uniform confidence bands over the budget curve and tests pre-specified equal-budget or cross-budget hypotheses without tuner re-executions.

## Key Experimental Results

### Main Results
On MMLU-Pro Math and Law across Random Search and DSPy tuners and 11 open-weight LLMs (Qwen family, Phi-3.5, Llama-3.1, InternLM, Mistral family, etc.) evaluated on a 4-budget grid $\mathcal{B}=\{500\text{K}, 1.5\text{M}, 3\text{M}, 6.5\text{M}\}$, SIREN is compared against 10,000-draw Monte Carlo reference targets $\theta^\star$ in terms of Directional Accuracy (correctly identifying tuned vs. default superiority) and signed bias (pp):

| Benchmark & Tuner | Summary Metric | M1 (Naive Max) | M2 (M1 + Wald) | M3 (Single Split) | M4 (Repeated Argmax + t) | SIREN (Ours) |
|---|---|---|---|---|---|---|
| **MMLU-Pro Math** (Random Search, 44 cells) | Directional match (dir)<br/>Mean bias (bias) | 37/44<br/>+1.37 pp | 37/44<br/>+1.37 pp | 35/44<br/>+1.62 pp | 29/44<br/>+2.16 pp | **42/44**<br/>**+0.04 pp** |
| **MMLU-Pro Math** (DSPy, 44 cells) | Directional match (dir)<br/>Mean bias (bias) | 34/44<br/>+1.43 pp | 34/44<br/>+1.43 pp | 31/44<br/>-0.37 pp | 39/44<br/>+0.67 pp | **43/44**<br/>**-0.05 pp** |
| **MMLU-Pro Law** (Random Search, 44 cells) | Directional match (dir)<br/>Mean bias (bias) | 15/44<br/>+1.90 pp | 15/44<br/>+1.90 pp | 20/44<br/>+1.73 pp | 27/44<br/>+1.17 pp | **42/44**<br/>**+0.08 pp** |
| **MMLU-Pro Law** (DSPy, 44 cells) | Directional match (dir)<br/>Mean bias (bias) | 40/44<br/>+1.01 pp | 40/44<br/>+1.01 pp | 35/44<br/>+0.43 pp | 40/44<br/>+0.08 pp | **40/44**<br/>**-0.20 pp** |

### Ablation Study
Controlled synthetic simulations validate theoretical assumptions across varying sample size $M$, candidate count $K$, margin gap $\Delta$, and search space size $H_A$:

| Configuration | Target Metric | Behavior & Observations |
|---|---|---|
| **Study A: Coverage Validation** ($M \in [100, 2000], K \in [2, 10]$) | 95% CI Empirical Coverage | Empirical coverage remains within 93.9%–95.9% of nominal; CI width contracts at the theoretical $M^{-1/2}$ rate (log-log slope -0.52). |
| **Study A: Runtime Efficiency** ($M=500, K=10, R=5$) | Wall-clock execution time | SIREN multiplier bootstrap takes **7.5 ms**, achieving a **37.6× speedup** over nonparametric item bootstrapping (281 ms) and $\sim 10^5\times$ over PromptEval. |
| **Study B: Near-Tie Nonregularity** ($\Delta \in [0.10, 0.30]$) | Empirical Coverage (Hard vs. Soft) | Hard argmax coverage collapses to **89.8%** (undercovering by 5.2 pp) due to zero-derivative blindness ($\sim 15\%$ missed std); smooth softmax holds at 94.7%–95.2%. |
| **Study C: Same-Data Optimism** ($H_A$ candidates 3 $\to$ 50) | Optimism Bias (Same-data vs. SIREN) | In identical-quality setups, same-data reporting inflates scores from +1.5 pp to **+4.0 pp** (94.0% false win rate); SIREN bias remains within -0.3 to +0.1 pp. |

### Key Findings
- **Naive Best-of Reporting Causes Systemic Optimism**: Across all real benchmarks, naive maximum reporting (M1/M2) consistently overestimates true procedure performance by +1.01 to +1.90 pp, flipping deployment verdicts in marginal or slight regression scenarios.
- **The Zero-Derivative Trap of Hard Selection**: Theory and experiments prove that hard argmax exhibits non-regularity in near-tie regimes; its derivative is zero almost everywhere, blinding standard influence functions to discrete selection jumps. Smooth stabilized selection restores valid nominal coverage.
- **Divergence from PromptEval**: While IRT-based PromptEval over-penalizes under sparse observations (-8.75 pp bias) and degrades to naive max under dense observations (+1.49 pp bias), SIREN targets procedure-level deployment performance with signed bias under 0.1 pp across all budget levels.

## Highlights & Insights
- **Conceptual Reframing of Adaptive Benchmarking**: Highlights the unrecognized winner's curse when benchmark items are reused inside iterative prompt and program optimization loops, identifying the tune-then-deploy procedure as the proper statistical estimand.
- **Elegant First-Order Linearization & Efficient Bootstrap**: Unifies held-out evaluation variance and derivative-weighted selection shifts into a computable per-item influence function, enabling simultaneous inference in milliseconds.
- **Pragmatic Guidance for LLM Deployment**: Eliminates fabricated gains stemming purely from extensive search budgets, preventing costly deployment misjudgments.

## Limitations & Future Work
- **Frozen Shortlist Assumption**: The formal theory currently assumes that the upstream search phase outputs a frozen candidate shortlist before the reporting phase begins; fully open-ended and dynamically generated candidates remain unmodeled.
- **Temperature Hyperparameter Dependency**: Soft selection requires choosing a softmax temperature $\tau$; excessive smoothing suppresses candidate distinctions, while tiny values approach the discontinuous non-regular regime of hard selection.
- **Future Directions**: Exploring automated data-adaptive temperature scaling and extending selection-aware inference to iterative multi-agent program optimization and continuous test-time alignment.

## Related Work & Insights
- **vs. PromptEval (Polo et al., 2024)**: PromptEval focuses on matrix completion over a pre-specified static prompt pool using item response theory, without accounting for selection bias from upstream tuners; SIREN conducts post-search inference directly on the full tune-then-deploy pipeline.
- **vs. Reusable Holdout & Differential Privacy (Dwork et al., 2015)**: Traditional privacy-preserving holdout mechanisms rely on threshold noise addition or ladder mechanisms; SIREN employs data splitting, smooth weighting, and multiplier bootstrapping to deliver exact confidence bands and hypothesis testing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates and solves the winner's curse in adaptive LLM prompt and program search from a formal statistical inference perspective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 11 open-weight LLMs, 2 tuner architectures, multiple difficult benchmarks, and comprehensive Monte Carlo synthetic validations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous and clear, providing seamless transitions from practical LLM benchmarking challenges to asymptotic theorems and proofs.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly usable, computationally efficient, and mathematically sound standard for adaptive LLM evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Multi-LLM Adaptive Conformal Inference for Reliable LLM Responses](../../ICLR2026/llm_evaluation/multi-llm_adaptive_conformal_inference_for_reliable_llm_response.md)
- [\[ICML 2026\] Margin-Adaptive Confidence Ranking for Reliable LLM Judgement](../../ICML2026/llm_evaluation/margin-adaptive_confidence_ranking_for_reliable_llm_judgement.md)
- [\[NeurIPS 2026\] Hidden Measurement Error in LLM Pipelines Distorts Annotation, Evaluation, and Benchmarking](hidden_measurement_error_in_llm_pipelines_distorts_annotation_evaluation_and_ben.md)
- [\[NeurIPS 2026\] TSNBench: Benchmarking LLM Proficiency in Time-Sensitive Networking](https://en.papernotes.org/NeurIPS2026/llm_evaluation/tsnbench_benchmarking_llm_proficiency_in_time-sensitive/)
- [\[ACL 2026\] Statistically Reliable LLM-Based Ranking Evaluation via Prediction-Powered Inference](../../ACL2026/llm_evaluation/statistically_reliable_llm-based_ranking_evaluation_via_prediction-powered_infer.md)

</div>

<!-- RELATED:END -->
