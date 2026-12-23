---
title: >-
  [Paper Note] Don't Always Pick the Highest-Performing Model: An Information Theoretic View of LLM Ensemble Selection
description: >-
  [NeurIPS 2026][LLM Evaluation][Large Language Models] Addressing the failure of the conventional "Top-k by accuracy" heuristic in LLM ensembling due to strong error correlations among models, this paper establishes an information-theoretic saturation error floor via a Gaussian-copula framework and proposes a Greedy Mutual Information (Greedy MI) subset selection algorithm that consistently outperforms strong accuracy-based baselines under identical query budgets.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "Large Language Models"
  - "Ensemble Methods"
  - "Mutual Information"
  - "Gaussian Copula"
  - "Correlated Errors"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/dont_always_pick_the_highest_performing_model_an_information_theoretic_view_of_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/dont_always_pick_the_highest_performing_model_an_information_theoretic_view_of_l/) for clean math rendering, diagrams, and cross-venue search.

# Don't Always Pick the Highest-Performing Model: An Information Theoretic View of LLM Ensemble Selection

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08003](https://arxiv.org/abs/2602.08003)  
**Area**: LLM Evaluation  
**Keywords**: Large Language Models, Ensemble Methods, Mutual Information, Gaussian Copula, Correlated Errors  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/dont_always_pick_the_highest_performing_model_an_information_theoretic_view_of_l/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/dont_always_pick_the_highest_performing_model_an_information_theoretic_view_of_l/)  

## TL;DR
Addressing the failure of the conventional "Top-k by accuracy" heuristic in LLM ensembling due to strong error correlations among models, this paper establishes an information-theoretic saturation error floor via a Gaussian-copula framework and proposes a Greedy Mutual Information (Greedy MI) subset selection algorithm that consistently outperforms strong accuracy-based baselines under identical query budgets.

## Background & Motivation
Large language models are increasingly deployed as general-purpose decision-making engines across diverse reasoning and classification tasks. Nevertheless, single-model outputs often suffer from instability due to reasoning gaps, prompt ambiguity, or out-of-distribution shifts. While ensembling multiple predictors is a foundational machine learning technique to enhance reliability and robustness, querying a full pool of proprietary and open-weight LLMs for every incoming request introduces prohibitive latency and monetary costs, making budgeted ensemble selection—selecting an optimal subset of models under a strict query budget—a critical practical challenge.

Standard ensemble selection approaches rely on the intuitive heuristic of choosing the most accurate models (Top-k selection). However, this heuristic frequently breaks down in modern LLM ecosystems. Models trained on overlapping web corpora, similar Transformer architectures, and aligned instruction datasets exhibit strongly correlated error patterns. Consequently, adding another top-performing model from a similar lineage often contributes little new information or even degrades ensemble accuracy by reinforcing shared failure modes and overpowering correct minority votes.

This tension demands a rigorous information-theoretic formulation that accounts for both individual predictive power and structural error dependencies. **The core idea is to frame budgeted ensemble selection as maximizing the mutual information between the ground truth and the selected models' predictions, using a Gaussian-copula to decouple marginal accuracies from latent correlation structures, prove a non-zero asymptotic error saturation floor, and derive a greedy mutual-information selection algorithm that balances model competence with cross-family diversity.**

## Method

### Overall Architecture
The framework focuses on a binary classification setting where a binary label $Y \in \{-1, +1\}$ is evaluated by a pool of $m$ candidate LLMs $[m]$. For a given instance, model $j$ produces a binary output $X_j \in \{-1, +1\}$, with the binary error indicator defined as $E_j = \mathbb{I}(X_j \neq Y)$. Given a query budget $k < m$, the objective is to find a subset $S \subseteq [m]$ with $|S| = k$ that minimizes the probability of error under the optimal Maximum A Posteriori (MAP) aggregation rule $\hat{Y}_{\text{MAP}}(\mathbf{X}_S) = \operatorname*{argmax}_{y \in \{-1, +1\}} \mathbb{P}(Y = y \mid \mathbf{X}_S = \mathbf{x}_S)$.

The methodology consists of three interconnected components: first, a Gaussian-copula framework that formally models the joint latent error distribution and separates marginal model accuracy from inter-model correlation; second, an exact information-theoretic decomposition of marginal mutual information gain that reveals the positive role of structured error correlation alongside an asymptotic saturation limit; and third, a data-driven Greedy MI selection algorithm that iteratively builds the ensemble by directly estimating conditional mutual information on a calibration split.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query and Candidate LLM Pool [m]"] --> B["Gaussian-Copula Latent Error Modeling<br/>Decouples Marginals and Correlation Matrix"]
    B --> C["Marginal Mutual Information Decomposition<br/>Accuracy - Redundancy + Error Correlation"]
    C --> D["Asymptotic Information Saturation Analysis<br/>Characterizes Non-Vanishing Error Floor"]
    D --> E["Greedy Mutual Information Subset Selection<br/>Stepwise Conditional MI Maximization"]
    E --> F["MAP Plug-in Aggregation for Prediction"]
```

### Key Designs

**1. Gaussian-Copula Latent Error Modeling: Decoupling Marginals from Dependency Structure**
To rigorously capture the cross-model error dependence without constraining individual performance, the paper introduces a latent Gaussian-copula model. A latent random vector $\mathbf{Z} = (Z_1, \dots, Z_m) \sim \mathcal{N}(\mathbf{0}, \mathbf{\Sigma})$ is defined, where $\mathbf{\Sigma} \in \mathbb{R}^{m \times m}$ is a correlation matrix with unit diagonal and off-diagonal entries $\rho_{ij}$ representing the pairwise latent correlation between models $i$ and $j$. The binary error indicator is generated by thresholding the latent variable:
$$E_j = \mathbb{I}(Z_j < \tau_j), \quad \tau_j = \Phi^{-1}(\epsilon_j)$$
where $\epsilon_j = \mathbb{P}(E_j = 1)$ is the marginal error rate of model $j$, and $\Phi(\cdot)$ denotes the standard normal CDF. In the equicorrelated case where $\rho_{ij} = \rho$, this reduces to a single-factor formulation $Z_j = \sqrt{\rho} U + \sqrt{1-\rho} \xi_j$, where $U \sim \mathcal{N}(0, 1)$ is a shared prompt-difficulty factor and $\xi_j \sim \mathcal{N}(0, 1)$ are independent individual noise terms. This formulation enables independent tuning of individual accuracies via $\tau_j$ while governing high-order joint failures via $\mathbf{\Sigma}$.

**2. Accuracy-Redundancy-Error Decomposition: Correcting mRMR's Indiscriminate Penalty**
When deciding whether to add model $j$ to an existing subset $S$, the marginal information gain is defined as the conditional mutual information $\Delta(j \mid S) \triangleq I(Y; X_j \mid \mathbf{X}_S)$. Under the label-invariant error assumption $(E_1, \dots, E_m) \perp Y$, the paper proves that $\Delta(j \mid S)$ decomposes into three distinct components:
$$\Delta(j \mid S) = I(Y; X_j) - I(X_j; \mathbf{X}_S) + I(E_j; E_S)$$
Traditional feature selection principles such as mRMR optimize only the first two terms by maximizing individual relevance $I(Y; X_j)$ while penalizing prediction redundancy $I(X_j; \mathbf{X}_S)$. In contrast, the third term, error correlation $I(E_j; E_S)$, enters with a positive sign. Counter-intuitively, correlated errors are beneficial when structured: knowing the shared failure patterns of $S$ allows the aggregator to decode the ground truth $Y$ more reliably. Penalizing all correlations blindly drives mRMR to prematurely pick weak, noisy models simply for output dissimilarity.

**3. MAP Asymptotic Saturation Limit: The Fundamental Bottleneck of Model Scaling**
Addressing whether ensembling an infinite number of correlated models can drive the classification error to zero, the paper proves a fundamental saturation limit. In an infinite ensemble governed by a Gaussian-copula with uniform correlation $\rho > 0$ and individual accuracy $\alpha = 1 - \epsilon > 1/2$, the error probability under the optimal MAP estimator does not vanish:
$$\lim_{m \to \infty} \mathbb{P}(\hat{Y}_{\text{MAP}} \neq Y) = \Phi\left(\frac{\Phi^{-1}(1-\alpha)}{\sqrt{\rho}}\right) > 0$$
This non-vanishing error floor stems not from aggregator sub-optimality, but from the information-theoretic capacity limit imposed by the shared latent difficulty factor $U$. Scaling ensemble size $m$ cannot overcome structural correlation; meaningful performance gains can only be realized by reducing the effective correlation $\rho$ through deliberate cross-family subset selection.

**4. Greedy Mutual Information Selection: Non-Parametric Stepwise Optimization**
Because finding the exact error-minimizing subset of size $k$ is combinatorially NP-hard, the paper develops a tractable stepwise greedy selection strategy. Starting from $S = \emptyset$, at each step $k$, the algorithm evaluates all unselected candidates $j \in [m] \setminus S_{k-1}$ by computing the empirical conditional mutual information $\hat{\Delta}(j \mid S_{k-1}) = \hat{I}(Y; X_j \mid \mathbf{X}_{S_{k-1}})$ directly from calibration frequency counts. At test time, predictions from the chosen subset $S$ are aggregated via an empirical plug-in MAP table, which incurs an aggregation time complexity of $\mathcal{O}((N_{\text{tr}} + N_{\text{te}}) k + 2^k)$ and negligible overhead compared to LLM API latency.

## Key Experimental Results

### Main Results
The framework is evaluated across two medical and general reasoning benchmarks—MEDMCQA (converted to binary verification, 8,366 samples) and MMLU (binary verification, 10,000 samples)—as well as the IMDB binary sentiment classification dataset (25,000 samples). The candidate pool comprises 12 to 13 state-of-the-art LLMs from OpenAI, Meta, Qwen, Moonshot, Google, Mistral, and Microsoft across three sampling temperatures (0.01, 0.3, 0.7) and multiple random splits.

The table below reports test error probabilities on MMLU across ensemble sizes $k$ with MAP aggregation, averaged over 30 independent evaluations (3 temperatures $\times$ 2 runs $\times$ 5 folds):

| Budget $k$ | Top-k (Accuracy) | Term 1 Only (Relevance) | Terms 1+2 (mRMR) | Greedy MI (Ours) | Error Reduction vs. Top-k |
|---|---|---|---|---|---|
| $k=1$ | $0.151 \pm 0.007$ | $0.151 \pm 0.007$ | $0.151 \pm 0.007$ | $0.151 \pm 0.007$ | $0.0\%$ |
| $k=2$ | $0.152 \pm 0.007$ | $0.152 \pm 0.007$ | $0.151 \pm 0.007$ | $0.151 \pm 0.008$ | $-0.1\%$ |
| $k=3$ | $0.152 \pm 0.007$ | $0.152 \pm 0.008$ | $0.151 \pm 0.007$ | $\mathbf{0.148 \pm 0.008}$ | $-0.4\%$ |
| $k=4$ | $0.150 \pm 0.005$ | $0.150 \pm 0.005$ | $0.150 \pm 0.007$ | $\mathbf{0.144 \pm 0.007}$ | $-0.6\%$ |
| $k=5$ | $0.149 \pm 0.007$ | $0.149 \pm 0.007$ | $0.149 \pm 0.008$ | $\mathbf{0.142 \pm 0.008}$ | $-0.7\%$ |
| $k=6$ | $0.149 \pm 0.007$ | $0.149 \pm 0.007$ | $0.149 \pm 0.008$ | $\mathbf{0.141 \pm 0.007}$ | $-0.8\%$ |
| $k=7$ | $0.150 \pm 0.007$ | $0.149 \pm 0.007$ | $0.151 \pm 0.008$ | $\mathbf{0.143 \pm 0.007}$ | $-0.7\%$ |
| $k=8$ | $0.151 \pm 0.006$ | $0.151 \pm 0.006$ | $0.150 \pm 0.007$ | $\mathbf{0.148 \pm 0.007}$ | $-0.3\%$ |

On MEDMCQA, Greedy MI similarly achieves its best test error rate of $16.3\%$ at $k=5$, outperforming Top-k selection ($17.0\%$) and mRMR ($17.3\%$) by a substantial margin in the practical budget range ($k=3 \sim 7$).

### Ablation Study
To understand why Greedy MI outperforms traditional diversity-seeking criteria, the authors analyze the actual models selected at each step on MEDMCQA (temperature 0.7, run 1):

| Step $k$ | Greedy MI Selected Model (Acc.) | Terms 1+2 / mRMR Selected Model (Acc.) | Structural Dynamics Analysis |
|---|---|---|---|
| $k=1$ | GPT-5-chat ($83.1\%$) | GPT-5-chat ($83.1\%$) | Both pick the single most accurate individual model |
| $k=2$ | + GPT-4.1 ($82.2\%$) | + LLaMA-3.1-8b ($66.0\%$) | mRMR prioritizes low output overlap, selecting a weak model |
| $k=3$ | + Qwen3-235b ($77.4\%$) | + GPT-4.1-nano ($66.8\%$) | Greedy MI branches to a strong rival family; mRMR continues choosing weak models |
| $k=4$ | + kimi-k2 ($76.3\%$) | + Claude-3.5-haiku ($70.7\%$) | Greedy MI builds a high-competence multi-family ensemble |
| $k=5$ | + Gemini-2.5-flash ($72.9\%$) | + Gemini-2.5-flash ($72.9\%$) | Greedy MI ensemble maintains an average individual accuracy of $>78\%$ |

### Key Findings
- **The Pitfall of Aggressive Diversity**: The mRMR baseline fails to match Greedy MI because its redundancy penalty $I(X_j; \mathbf{X}_S)$ forces the selection of low-accuracy models (e.g., LLaMA-3.1-8b at $66.0\%$ and GPT-4.1-nano at $66.8\%$) early in the process, dragging down ensemble quality. In contrast, Greedy MI recognizes that correlated errors provide structured signals, allowing it to select high-performing models across distinct families (OpenAI, Qwen, Moonshot, Google).
- **Sweet Spot in Mid-Range Budgets**: Across both MMLU and MEDMCQA, the greatest performance advantage over Top-k occurs in the budget-relevant regime of $k=3$ to $k=7$. In this range, cross-family diversity breaks the correlated failure modes of top models without diluting the pool with sub-par predictors.
- **Aggregator Saturation and Pattern Sparsity**: For large ensemble sizes ($k \ge 10$), performance begins to degrade for all methods (reaching $0.171$ error on MMLU at $k=13$). This stems from both the theoretical saturation floor and empirical estimation noise, as estimating the MAP lookup table over $2^k$ output states on finite calibration data becomes severely undersampled.

## Highlights & Insights
- **Rigorous Theoretical Grounding**: By using the Gaussian-copula to model correlated decisions, the paper proves that Top-k selection is strictly optimal under independence, but fundamentally limited under correlation by a non-vanishing error floor $\Phi(\Phi^{-1}(1-\alpha)/\sqrt{\rho})$.
- **Reframing Ensemble Diversity**: Counter to the intuitive heuristic that any correlation is harmful, the information-theoretic decomposition formally establishes that structured error correlation $I(E_j; E_S)$ provides positive mutual information gain that can be exploited for error correction.
- **Plug-and-Play Practicality**: Greedy MI requires no parameter updates, fine-tuning, or complex meta-learners. It uses simple empirical counts from a calibration set, introducing zero latency overhead to standard LLM inference pipelines.

## Limitations & Future Work
- **Restriction to Binary Decisions**: The current theoretical derivations and empirical verifications are formulated for binary classification ($Y \in \{-1, +1\}$), which does not directly translate to open-ended generation, long-form reasoning, or structured outputs.
- **Exponential Complexity of Discrete MAP**: The empirical MAP aggregator scales with $2^k$, leading to high variance and noisy lookups when $k$ exceeds 10; continuous Gaussian-copula posterior estimators or parametric Bayesian aggregation could mitigate this bottleneck.
- **Static vs. Instance-Adaptive Routing**: The algorithm currently selects a static model subset $S$ for all queries. Integrating dynamic difficulty estimation $D$ could allow instance-level adaptive routing to further optimize cost and accuracy.

## Related Work & Insights
- **vs. Top-k Heuristics (Standard Voting)**: Selecting top-performing models sequentially stacks models with high correlation ($\rho \approx 0.8$), leading to synchronized errors. Greedy MI consistently achieves $0.6\% \sim 0.8\%$ lower error under identical query budgets by encouraging cross-family independence.
- **vs. mRMR Feature Selection (Peng et al., 2005)**: Traditional feature selection penalizes all inter-model correlations indiscriminately, sacrificing individual accuracy for low redundancy; Greedy MI retains high-accuracy models by incorporating the positive error correlation term.
- **vs. LLM-TOPLA (Tekin et al., 2024) & MUSE (Kruse et al., 2025)**: While prior work explored empirical diversity heuristics (focal diversity, Jensen-Shannon divergence), this work provides the first closed-form saturation theorems and an exact mutual information decomposition for correlated LLMs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first Gaussian-copula and information-theoretic framework for LLM ensemble selection with explicit saturation limits.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous validation across 3 benchmarks, 13 diverse models, multiple temperatures, and detailed aggregation ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, insightful problem framing, and strong connection between theory and empirical observations.
- Value: ⭐⭐⭐⭐⭐ Highly valuable for designing cost-effective, reliable multi-model LLM systems and model routing architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Language Model Goal Selection Differs from Humans in a Self-Directed Learning Task](https://en.papernotes.org/NeurIPS2026/llm_evaluation/language_model_goal_selection_differs_from_humans_in_a_self_directed_learning_ta/)
- [\[ICLR 2026\] Don't Pass@k: A Bayesian Framework for Large Language Model Evaluation](../../ICLR2026/llm_evaluation/dont_passk_a_bayesian_framework_for_large_language_model_evaluation.md)
- [\[NeurIPS 2026\] CruxBench: A Benchmark of Information Discovery](https://en.papernotes.org/NeurIPS2026/llm_evaluation/cruxbench_a_benchmark_of_information_discovery/)
- [\[NeurIPS 2026\] Efficient Benchmarking Is Just Feature Selection and Multiple Regression](efficient_benchmarking_is_just_feature_selection_and_multiple_regression.md)
- [\[ICLR 2026\] When to Ensemble: Identifying Token-Level Points for Stable and Fast LLM Ensembling](../../ICLR2026/llm_evaluation/when_to_ensemble_identifying_token-level_points_for_stable_and_fast_llm_ensembli.md)

</div>

<!-- RELATED:END -->
