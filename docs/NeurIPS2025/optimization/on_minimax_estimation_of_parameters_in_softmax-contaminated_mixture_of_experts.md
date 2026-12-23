---
title: >-
  [Paper Note] On Minimax Estimation of Parameters in Softmax-Contaminated Mixture of Experts
description: >-
  [NeurIPS 2025][Optimization][Mixture of Experts] This paper presents the first systematic theoretical analysis of contaminated MoE models with softmax gating. It introduces the distinguishability condition, proving that MLE achieves the minimax-optimal parametric rate $\widetilde{\mathcal{O}}(n^{-1/2})$ when the condition holds, and revealing the fundamental mechanism behind significantly degraded estimation rates when the condition fails (i.e.…
tags:
  - "NeurIPS 2025"
  - "Optimization"
  - "Mixture of Experts"
  - "Parameter Estimation"
  - "Minimax Optimality"
  - "Distinguishability"
  - "Fine-Tuning Theory"
date: 2026-05-08
content_hash: e026c3f274081d2c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts/) for clean math rendering, diagrams, and cross-venue search.

# On Minimax Estimation of Parameters in Softmax-Contaminated Mixture of Experts

**Conference**: NeurIPS 2025
**arXiv**: [2505.18455](https://arxiv.org/abs/2505.18455)  
**Code**: None  
**Area**: Optimization
**Keywords**: Mixture of Experts, Softmax Gating, Parameter Estimation, Minimax Optimality, Distinguishability  
**Web**: [https://en.papernotes.org/NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts/](https://en.papernotes.org/NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts/)  

## TL;DR

This paper presents the first systematic theoretical analysis of contaminated MoE models with softmax gating. It introduces the distinguishability condition, proving that MLE achieves the minimax-optimal parametric rate $\widetilde{\mathcal{O}}(n^{-1/2})$ when the condition holds, and revealing the fundamental mechanism behind significantly degraded estimation rates when the condition fails (i.e., when prompt and pretrained model knowledge overlap).

## Background & Motivation

MoE models dynamically assign input-dependent weights to multiple sub-models via a gating network, and are widely used in NLP, CV, and multimodal domains. In parameter-efficient fine-tuning (e.g., prefix tuning), the model can be interpreted as a **contaminated MoE**: a frozen pretrained expert combined with a trainable prompt expert.

**Existing Theoretical Gaps**:

(1) **Limitations of input-independent gating**: Prior work by Yan et al. and Nguyen et al. studied only contaminated MoE with input-independent gating, where the mixture weight is a constant $\lambda^*$—highly unrealistic in practice. Real systems employ softmax gating $\frac{\exp(\beta^{\top}x + \tau)}{1 + \exp(\beta^{\top}x + \tau)}$, where weights depend on the input.

(2) **Parameters varying with sample size**: Prior MoE theory assumes the true parameter $G^*$ is fixed regardless of sample size $n$, yielding only pointwise convergence rates. This paper allows $G^*$ to depend on $n$, establishing **uniform** convergence rates that are more practically relevant and indispensable for minimax analysis.

(3) **Core Question**: What happens to parameter estimation when the prompt learns knowledge that highly overlaps with the pretrained model? Does softmax gating offer advantages over constant gating?

**Key Insight**: The paper introduces "distinguishability" as a novel analytical concept, partitioning the problem into distinguishable and non-distinguishable settings and establishing upper bounds with matching minimax lower bounds in each case.

## Method

### Overall Architecture

Consider the softmax contaminated MoE model:

$$p_{G_*}(y|x) = \frac{1}{1+\exp(\beta^{*\top}x + \tau^*)} f_0(y|h_0(x,\eta_0), \nu_0) + \frac{\exp(\beta^{*\top}x + \tau^*)}{1+\exp(\beta^{*\top}x + \tau^*)} f(y|h(x,\eta^*), \nu^*)$$

where $f_0$ is the frozen pretrained model (known), $f$ is the Gaussian prompt model (unknown), and $G_* = (\beta^*, \tau^*, \eta^*, \nu^*)$ are the parameters to be estimated. Maximum likelihood estimation (MLE) is used to estimate $G_*$.

### Key Designs

1. **Distinguishability Condition (Definition 1)**:
    - Function: Defines when the pretrained model $f_0$ is "distinguishable" from the prompt model $f$.
    - Mechanism: Requires that no non-trivial linear combination of $f_0$, $f$, and their first-order partial derivatives equals zero. Intuitively, this rules out the scenario where the prompt learns knowledge identical to that of the pretrained model.
    - Key Property (Proposition 1): **If the pretrained model $f_0$ does not belong to the Gaussian density family, it is automatically distinguishable from the prompt model $f$.** Conversely, if $f_0$ is also Gaussian and $h_0 = h$ (same expert structure), distinguishability is violated.

2. **Analysis under the Distinguishable Setting (Theorems 1 & 2)**:
    - Function: Establishes the convergence rate of MLE and the minimax lower bound under the distinguishability condition.
    - Core Result: All parameter estimators ($\hat{\beta}_n, \hat{\tau}_n, \hat{\eta}_n, \hat{\nu}_n$) converge at the parametric rate $\widetilde{\mathcal{O}}(n^{-1/2})$, matching the minimax lower bound up to logarithmic factors—i.e., **minimax optimal**.
    - Key Finding: Under softmax gating, the estimation rate for prompt parameters $\eta^*, \nu^*$ is $\widetilde{\mathcal{O}}(n^{-1/2})$, improving upon the input-independent gating rate of $\widetilde{\mathcal{O}}(n^{-1/2} (\lambda^*)^{-1})$, which depends on how fast the gating parameter tends to zero.

3. **Analysis under the Non-Distinguishable Setting (Theorems 3 & 4)**:
    - Function: Characterizes estimation rates when prompt parameters $(\eta^*, \nu^*)$ approach pretrained parameters $(\eta_0, \nu_0)$.
    - Core Result: Estimation rates degrade significantly, depending on the distance $\|(\Delta\eta^*, \Delta\nu^*)\|$ between prompt and pretrained parameters.
    - Specific Rates: The estimation error of $\exp(\hat{\tau}_n)$ is $\widetilde{\mathcal{O}}(n^{-1/2} \cdot \|(\Delta\eta^*, \Delta\nu^*)\|^{-2})$; the estimation error of $(\hat{\beta}_n, \hat{\eta}_n, \hat{\nu}_n)$ is $\widetilde{\mathcal{O}}(n^{-1/2} \cdot \|(\Delta\eta^*, \Delta\nu^*)\|^{-1})$.
    - Example: If $(\eta^*, \nu^*)$ approaches $(\eta_0, \nu_0)$ at rate $\mathcal{O}(n^{-1/8})$, the gating parameter estimation rate degrades to $\mathcal{O}(n^{-1/4})$ and the expert parameter rate to $\mathcal{O}(n^{-3/8})$.

### Strong Identifiability Condition

To handle Taylor expansions in the non-distinguishable setting, Definition 2 requires the first- and second-order partial derivatives of the expert function $h$ to satisfy three groups of linear independence conditions. Examples satisfying this condition include $h(x,\eta) = \text{GELU}(\eta^\top x)$, $\text{sigmoid}(\eta^\top x)$, and $\tanh(\eta^\top x)$; $\text{ReLU}(\eta^\top x)$ does not satisfy it, as its second-order derivatives vanish almost everywhere.

## Key Experimental Results

### Main Results (Synthetic Data Validation)

| Setting | Parameter | Theoretical Rate | Empirical Rate |
|---------|-----------|-----------------|----------------|
| Distinguishable ($f_0$=Laplace) | $\hat{\beta}_n$ | $\mathcal{O}(n^{-1/2})$ | $\mathcal{O}(n^{-0.45})$ |
| Distinguishable | $\hat{\tau}_n$ | $\mathcal{O}(n^{-1/2})$ | $\mathcal{O}(n^{-0.52})$ |
| Distinguishable | $\hat{\eta}_n$ | $\mathcal{O}(n^{-1/2})$ | $\mathcal{O}(n^{-0.50})$ |
| Distinguishable | $\hat{\nu}_n$ | $\mathcal{O}(n^{-1/2})$ | $\mathcal{O}(n^{-0.54})$ |

### Ablation Study (Non-Distinguishable Setting)

| Varying Parameter | Rate of $\exp(\hat{\tau}_n)$ | Theoretical Prediction | Rate of $(\hat{\beta}_n, \hat{\eta}_n, \hat{\nu}_n)$ | Theoretical Prediction |
|-------------------|------------------------------|------------------------|------------------------------------------------------|------------------------|
| $\eta^*$ approaches $\eta_0$ at $n^{-1/8}$ | $\mathcal{O}(n^{-0.23})$ | $\mathcal{O}(n^{-1/4})$ | $\mathcal{O}(n^{-0.37\sim0.39})$ | $\mathcal{O}(n^{-3/8})$ |
| $\nu^*$ approaches $\nu_0$ at $n^{-1/8}$ | $\mathcal{O}(n^{-0.22})$ | $\mathcal{O}(n^{-1/4})$ | $\mathcal{O}(n^{-0.37\sim0.39})$ | $\mathcal{O}(n^{-3/8})$ |

Empirical results closely match theoretical predictions, validating the accuracy of the theoretical analysis.

### Key Findings

- **Softmax gating outperforms constant gating**: In the distinguishable setting, softmax gating eliminates the dependence of prompt parameter estimation on the gating parameter, improving the rate from $\widetilde{\mathcal{O}}(n^{-1/2}(\lambda^*)^{-1})$ to $\widetilde{\mathcal{O}}(n^{-1/2})$.
- **Knowledge overlap is the fundamental challenge**: When the prompt learns knowledge overlapping with the pretrained model, gating parameter estimation error is amplified by $\|(\Delta\eta^*, \Delta\nu^*)\|^{-2}$ and expert parameter error by $\|(\Delta\eta^*, \Delta\nu^*)\|^{-1}$.
- **Density estimation is unaffected**: Regardless of distinguishability, the Hellinger distance for model density estimation always maintains the parametric rate $\widetilde{\mathcal{O}}(n^{-1/2})$.

## Highlights & Insights

1. **Clear problem motivation**: Formalizing parameter-efficient fine-tuning (prefix tuning) as a contaminated MoE model provides a new statistical perspective for fine-tuning theory.
2. **Elegant distinguishability concept**: A concise analytical condition precisely captures the practical concern of "whether the prompt learns knowledge already possessed by the pretrained model."
3. **Theoretical completeness**: Upper and lower bounds match (minimax optimal), with complementary analyses in both settings.
4. **Practical guidance**: The theory directly suggests (1) using softmax gating rather than constant gating; (2) designing prompt models to learn expertise distinct from that of the pretrained model.

## Limitations & Future Work

- Only the single prompt model case is considered; analysis for multiple prompts (multi-task fine-tuning) is left for future work.
- The prompt is restricted to the Gaussian density family; extension to more general distribution families (e.g., mixture distributions) remains to be studied.
- Experiments are conducted only on synthetic data; empirical support from real LLM fine-tuning scenarios is lacking.
- The strong identifiability condition (Definition 2) does not hold for ReLU networks, limiting direct applicability to mainstream architectures.
- Elimination of logarithmic factors in the theoretical rates requires more refined analysis.

## Related Work & Insights

- Builds upon the MoE theory research lineage: Ho et al. (2022) on Gaussian MoE → Nguyen et al. (2023) on softmax gating MoE → Yan et al. (2025) on input-independent contaminated MoE → this paper on softmax contaminated MoE.
- Provides theoretical insights for understanding fine-tuning methods such as prompt tuning and LoRA: prompts should learn knowledge **complementary** to, rather than overlapping with, the pretrained model.
- The distinguishability concept may generalize to broader model combination and ensemble scenarios.

## Rating

- Novelty: ⭐⭐⭐⭐
- Experimental Thoroughness: ⭐⭐⭐
- Writing Quality: ⭐⭐⭐⭐
- Value: ⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] FlyLoRA: Boosting Task Decoupling and Parameter Efficiency via Implicit Rank-Wise Mixture-of-Experts](flylora_boosting_task_decoupling_and_parameter_efficiency_via_implicit_rank-wise.md)
- [\[NeurIPS 2025\] Near-Exponential Savings for Mean Estimation with Active Learning](near-exponential_savings_for_mean_estimation_with_active_learning.md)
- [\[NeurIPS 2025\] Robust Estimation Under Heterogeneous Corruption Rates](robust_estimation_under_heterogeneous_corruption_rates.md)
- [\[ICML 2025\] Learning Mixtures of Experts with EM: A Mirror Descent Perspective](../../ICML2025/optimization/learning_mixtures_of_experts_with_em_a_mirror_descent_perspective.md)
- [\[ICML 2025\] Understanding the Statistical Accuracy-Communication Trade-off in Personalized Federated Learning with Minimax Guarantees](../../ICML2025/optimization/understanding_the_statistical_accuracy-communication_trade-off_in_personalized_f.md)

</div>

<!-- RELATED:END -->
