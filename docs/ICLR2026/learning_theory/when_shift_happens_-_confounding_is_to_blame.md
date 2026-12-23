---
title: >-
  [Paper Note] When Shift Happens - Confounding is to Blame
description: >-
  [ICLR 2026][Learning Theory][Hidden Confounding] A predictive-information decomposition explains how hidden confounding shift makes environment-specific relationships and informative proxy covariates useful for OOD generalization.
tags:
  - ICLR 2026
  - learning_theory
date: 2026-05-08
content_hash: 602cd15a89dae6d2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2026/learning_theory/when_shift_happens_-_confounding_is_to_blame/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2026/learning_theory/when_shift_happens_-_confounding_is_to_blame/) for clean math rendering, diagrams, and cross-venue search.

# When Shift Happens - Confounding is to Blame

**Conference**: ICLR 2026<br>
**Paper**: [OpenReview](https://openreview.net/forum?id=sFjxg8cyJS)<br>
**Code**: [Confounding_is_to_Blame](https://github.com/gautam0707/Confounding_is_to_Blame)<br>
**Area**: Learning Theory / OOD Generalization<br>
**Keywords**: Distribution shift, hidden confounding, causal invariance, predictive information decomposition, covariate selection  
**Web**: [https://en.papernotes.org/ICLR2026/learning_theory/when_shift_happens_-_confounding_is_to_blame/](https://en.papernotes.org/ICLR2026/learning_theory/when_shift_happens_-_confounding_is_to_blame/)  

## TL;DR

The paper uses causal graphs and information theory to explain why, under hidden confounding shift, predicting well can require learning environment-specific relationships rather than enforcing invariance. The analysis accounts for why ERM can outperform specialized OOD methods and why adding informative noncausal covariates can help; experiments on eight tabular datasets and synthetic data illustrate these findings.

## Background & Motivation

Many methods for out-of-distribution (OOD) generalization, such as IRM, VREX, and Group DRO, seek to exploit statistical relationships that hold across environments. Classical shift assumptions provide examples of what can remain stable: under label shift, $P(X\mid Y)$ stays fixed; under covariate shift, $P(Y\mid X)$ stays fixed. If a truly invariant relationship can be identified, it can support prediction in a new environment.

Empirical results complicate this picture. With careful model selection, ordinary empirical risk minimization (ERM) often matches or beats specialized OOD methods. Nastl and Hardt (2024) also found that training on all available covariates, rather than only the causal subset, often improved generalization across 16 real tabular datasets. Why would an ostensibly less stable feature set help?

A hidden confounder changes the problem. If an unobserved variable $U$ affects both inputs $X$ and targets $Y$, and $P(U)$ changes across environments, several kinds of shift can occur together. Neither a fixed $P(X\mid Y)$ nor a fixed $P(Y\mid X)$ can then be taken for granted. Instead of proposing another algorithm, the authors decompose the information that the prediction $\hat Y$ carries about the label $Y$, then use causal graphs and d-separation to study which terms matter when the shift is driven by $U$.

## Method

### Overall Architecture

This is an explanatory framework, not a trainable pipeline. Theorem 4.1 decomposes predictive information into six terms and relates existing OOD methods to the terms they target. Theorem 4.2 specializes that decomposition to hidden confounding and clarifies the role of environment-specific information. Proposition 4.1 then tracks what changes when the input includes informative proxy covariates.

Write $\hat Y=(f\circ\phi)(X)$, where $\phi$ is a feature map and $f$ a classifier. The environment variable $E$ indexes changes in $P(U)$. Mutual information links the graph to distributional differences: $I(X;E)$ measures marginal covariate shift, $I(Y;E)$ label shift, $I(X;E\mid Y)$ conditional covariate shift, and $I(Y;E\mid X)$ concept shift.

### Key Designs

**1. Decompose predictive information to compare OOD objectives**

In the general setting, covariates may include both causes and effects of $Y$. Theorem 4.1 gives the following decomposition:

$$I(Y;\hat Y)=\underbrace{I(\phi(X);Y\mid E)}_{\text{conditional information}}-\frac{\overbrace{I(\phi(X);E\mid Y)}^{\text{variation}}}{2}+\frac{\overbrace{I(Y;E)}^{\text{label shift}}}{2}+\frac{\overbrace{I(\phi(X);E)}^{\text{feature shift}}}{2}-\frac{\overbrace{I(Y;E\mid \phi(X))}^{\text{concept shift}}}{2}-\underbrace{I(\phi(X);Y\mid \hat Y)}_{\text{residual}}$$

The terms provide a common vocabulary for methods with different training objectives. In the paper's interpretation, IRM targets variation, DANN suppresses feature shift by hiding domain information from the representation, and CDAN aligns feature–label distributions across domains. The feature-shift term has a positive sign, so erasing environment information is not, on its own, a guarantee of better prediction. These terms need not change independently.

**2. Under hidden confounding, retain information that helps within environments**

The paper considers a common cause $U\to X$ and $U\to Y$, separately analyzing the cases $X\to Y$ and $Y\to X$. Conditioning can open or block different paths; for example, conditioning on $Y$ can open the collider path $\phi(X)\leftarrow X\to Y\leftarrow U\leftarrow E$. Under the structural assumptions of Theorem 4.2, the shift terms cancel in aggregate, yielding:

$$I(Y;\hat Y)=\underbrace{I(\phi(X);Y\mid E)}_{\text{conditional information}}-\underbrace{I(\phi(X);Y\mid \hat Y)}_{\text{residual}}$$

The first term measures how informative the representation is about the label within each environment; the second measures label information left unused by the prediction. The distinction helps explain the example in Fig. 2: pooling the data can yield a trend opposite to the one within environments, whereas environment-specific statistics can act as proxies for the hidden confounder and recover the relationship useful for prediction. It also motivates the comparison to a mixture of experts that assigns an expert to each confounder value under suitable proxy and support assumptions.

**3. Use informative noncausal covariates as proxies, not as presumed causes**

The paper calls $X_I$ informative when it is neither an ancestor nor a descendant of $Y$ but remains associated with $Y$ conditional on the other covariates $X$ and environment $E$: $Y\not\perp X_I\mid X,E$. For instance, a variable that carries information about $U$ can help predict $Y$ even if intervening on that variable would not change $Y$.

Under the conditions of Proposition 4.1, adding an informative covariate raises conditional information and feature shift and lowers concept shift, but it can also amplify variation. The practical implication is to seek proxies that carry predictive information, not to assume every extra variable helps. The experiments below show both improvements and cases where the gain levels off or reverses.

## Key Experimental Results

The evaluation uses eight real tabular datasets from TableShift—Food Stamps, Readmission, Income, Public Coverage, Unemployment, Diabetes, Hypertension, and ASSISTments—and synthetic data. Mutual information is estimated with the KSG estimator in NPEET. The comparison includes ERM models (XGBoost and MLP), domain-generalization methods (IRM and VREX), and Group DRO.

### Main Results

The reported estimates show multiple types of shift occurring together; the study uses one-sample tests against zero. Selected datasets are shown below.

| Dataset | Conditional covariate shift $I(X;E\mid Y)$ | Label shift $I(Y;E)$ | Covariate shift $I(X;E)$ | Concept shift $I(Y;E\mid X)$ |
|---|---:|---:|---:|---:|
| Readmission | 0.107 | 0.068 | 0.097 | 2.032 |
| Food Stamps | 0.126 | 0.030 | 0.108 | 2.118 |
| Public Coverage | 0.231 | 0.412 | 0.222 | 1.945 |
| ASSISTments | 0.293 | 0.260 | 0.306 | 0.367 |

Across five methods and eight datasets, the Spearman correlation between conditional information minus the residual and test accuracy was $\rho=0.93$ in distribution and $\rho=0.80$ out of distribution.

### Ablation Study

Following Nastl and Hardt (2024), the paper compares three nested sets: causal (C), arguably causal (AC), and all (A). Sign consistency measures how often a term moves in the expected beneficial direction as accuracy improves: upward for conditional information (CI), downward for concept shift (CS).

| Method | CI consistency | CS consistency | OOD test (C), % | OOD test (AC), % | OOD test (A), % |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.92 | 0.79 | 64.35 | 72.80 | 72.90 |
| MLP | 0.65 | 0.85 | 62.03 | 67.92 | 66.93 |
| Group DRO | 0.69 | 0.90 | 61.95 | 66.64 | 65.87 |
| IRM | 0.71 | 0.88 | 61.14 | 61.18 | 62.75 |
| VREX | 0.52 | 0.85 | 60.40 | 65.57 | 65.21 |

### Key Findings

- **Conditional information differentiates the methods**: Concept-shift sign consistency is relatively high across models, but XGBoost has the highest conditional-information consistency (0.92) and the strongest OOD accuracy with all covariates (72.90% versus 62.75% for IRM). This is consistent with the emphasis on conditional information in Theorem 4.2.
- **Adding Covariates is Generally Beneficial, but Gains Diminish/Occasional Regression**: From C $\to$ AC $\to$ A, OOD accuracy increases for most methods (e.g., XGB 64.35 $\to$ 72.80 $\to$ 72.90), validating Proposition 4.1; however, MLP/GDRO show slight regression on A, indicating the side effect of amplified variation may manifest in some methods.
- **Invariance Methods Lose Out Significantly**: IRM's ID/OOD accuracy is lower across the board (OOD at only 61.14% on subset C), consistent with the theoretical judgment that pure invariance is sub-optimal under hidden confounding.
- **Synthetic Data Validation**: Under the known causal structure $U\to X, U\to Y, X\to Y, U\to X_I$, as the number of proxy variables $|X_I|$ increases, MSE decreases, conditional information amount and feature shift increase, and concept shift decreases (Fig. 4), consistent with the theory.

## Highlights & Insights
- **One Decomposition to Rule Them All**: Mapping methods like IRM / DANN / CDAN / GDRO as "manipulating a specific term in the predictive information decomposition" provides a highly reusable perspective — new OOD methods can be understood by asking which term they maximize or minimize.
- **The "Collapse" is the Strongest Step**: Using d-separation to make the six-term decomposition collapse precisely into two terms under hidden confounding turns the "what to learn" question from vague engineering intuition into a provable conclusion (learn environment-specific relationships, don't erase environment information), simultaneously explaining why ERM wins, MoE is sensible, and invariance methods fail.
- **Vindicating "Counter-intuitive Empirical Results"**: Changing "adding non-causal covariates is better" from a phenomenon that seems to violate causal intuition into an inevitable result of "proxies decreasing concept shift and raising conditional information amount" provides a theoretically grounded criterion for covariate selection (find proxies informative about $U$ or $Y$).
- **Transferable Thinking**: Using environment-specific statistics as proxies for hidden confounding to perform backdoor adjustment is transferable to any prediction task with unobserved confounding — one does not need to explicitly model $U$, but rather feed in enough environment/proxy information to recover the correct relationship.

## Limitations & Future Work
- **Explanation over Solution**: The authors explicitly state the target is explaining phenomena rather than providing a specific algorithm for hidden confounding shift; how to design new methods based on this remains an open question.
- **Theory Relies on Structural Assumptions**: The clean collapse in Theorem 4.2 depends on a clear unidirectional structure $X\to Y$ or $Y\to X$. In real data, $X\leftrightarrow Y$ is mixed (though the authors note $X\to Y$ dominates in 11 of 16 benchmarks); under more general entangled structures, the conclusion strength will be discounted.
- **Fragility of Mutual Information Estimation**: All conclusions are built on KSG mutual information estimation. In high-dimensional/small-sample settings, estimation bias might affect the reliability of measures like sign consistency; the paper does not deeply discuss the impact of estimation error.
- **Realism of Proxy Assumptions**: Proposition 4.1 requires $X_I$ to be an effective proxy for $U$/$Y$ and satisfy conditional independence, which is hard to verify in reality. The authors also list "handling entangled shifts without untestable proxy assumptions" as future work.
- **Potential Improvements**: Possible directions include quantifying the "cost of obtaining non-causal covariates vs accuracy gain," incorporating the side effects of amplified variation into explicit regularization, and modeling uncertainty regarding unobserved confounding into a new OOD-robust paradigm.

## Related Work & Insights
- **vs Nastl & Hardt (2024)**: They empirically found that "using all covariates is Pareto dominant for ID/OOD," but only provided the phenomenon without theory; this paper uses predictive information decomposition + Proposition 4.1 to explain why — adding covariates lowers concept shift and raises conditional information amount.
- **vs IRM / VREX / Group DRO**: These methods maximize/minimize specific terms in the decomposition (e.g., IRM suppresses variation, GDRO resists label shift); this paper proves these terms cancel out and are no longer the correct objective under hidden confounding, explaining why they are often outperformed by ERM.
- **vs Prashant et al. (2025)**: They proposed MoE (one expert per confounder value) for confounding shift; this paper proves MoE is equivalent to maximizing conditional information amount $I(\phi(X);Y\mid E)$, providing it with a theoretical basis while noting its assumptions of "confounder support overlap + discrete proxies" are strong, calling for more general methods.
- **vs anchor regression (Rothenhäusler et al., 2021) / Eastwood et al. (2023)**: The former performs a linear trade-off between "all covariates" and "purely causal covariates"; the latter argues unstable covariates can help when conditionally independent. This paper unifies these perspectives into a framework of "how adding proxies alters shift terms under hidden confounding."

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies "why ERM wins" and "why non-causal covariates help" using a predictive information decomposition, offering a highly novel perspective.
- Experimental Thoroughness: ⭐⭐⭐⭐ Systematically validated with 8 real-world datasets + synthetic data + 5 method classes, though validation for estimation errors and general causal structures is slightly lacking.
- Writing Quality: ⭐⭐⭐⭐ Causal-information-theoretic reasoning is rigorous and motivations are clear; however, d-separation and multi-term decomposition present a hurdle for non-expert readers.
- Value: ⭐⭐⭐⭐⭐ Provides a theoretically grounded guide for OOD generalization and covariate selection (learn environment-specific relations, collect informative proxies), with broad impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

```mermaid
graph TD
    A[When Shift Happens - Confounding is to Blame (ICLR 2026)]
    B[Nastl & Hardt, 2024: All Covariates Often Pareto Dominate]
    C[Prashant et al., 2025: MoE for Hidden Confounding]
    D[Arjovsky et al., 2019: Invariant Risk Minimization]
    
    B -->|Empirical Foundation| A
    C -->|Specific Solution Explained| A
    D -->|Invariance Baseline| A
    A -->|Theoretical Explanation| B
```

- **Nastl, J., & Hardt, M. (2024).** Predictive models often perform better when trained on all available features, rather than just causal ones. *arXiv preprint*.
- **Prashant, K., et al. (2025).** Mixture of Experts for Handling Hidden Confounding in Out-of-Distribution Generalization. *ICLR 2025*.
- **Arjovsky, M., et al. (2019).** Invariant Risk Minimization. *arXiv preprint*.
</div>

<!-- RELATED:END -->

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] When Bias Meets Trainability: Connecting Theories of Initialization](when_bias_meets_trainability_connecting_theories_of_initialization.md)
- [\[ICLR 2026\] Neyman-Pearson Classification under Both Null and Alternative Distributions Shift](neyman-pearson_classification_under_both_null_and_alternative_distributions_shif.md)
- [\[ICLR 2026\] Know When to Abstain: Optimal Selective Classification with Likelihood Ratios](know_when_to_abstain_optimal_selective_classification_with_likelihood_ratios.md)
- [\[ICLR 2026\] Why Ask One When You Can Ask k? Learning-to-Defer to the Top-k Experts](why_ask_one_when_you_can_ask_k_learning-to-defer_to_the_top-k_experts.md)
- [\[ICML 2026\] When Sample Selection Bias Precipitates Model Collapse](../../ICML2026/learning_theory/when_sample_selection_bias_precipitates_model_collapse.md)

</div>

<!-- RELATED:END -->
