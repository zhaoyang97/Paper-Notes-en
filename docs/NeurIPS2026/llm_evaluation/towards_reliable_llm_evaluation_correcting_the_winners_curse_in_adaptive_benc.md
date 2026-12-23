---
title: >-
  [Paper Note] Towards Reliable LLM Evaluation: Correcting the Winner’s Curse in Adaptive Benchmarking
description: >-
  [NeurIPS 2026][LLM Evaluation][Winner's Curse] Proposes SIREN, a selection-aware repeated-split protocol with Gaussian multiplier bootstrap that corrects the optimistic winner's curse in adaptive prompt and program benchmarking.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Winner's Curse
  - Adaptive Benchmarking
  - Multiplier Bootstrap
date: 2026-12-01
content_hash: 2605059730000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benc/) for clean math rendering, diagrams, and cross-venue search.

# Towards Reliable LLM Evaluation: Correcting the Winner’s Curse in Adaptive Benchmarking

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05973](https://arxiv.org/abs/2605.05973)  
**Code**: [https://github.com/jznmsl/siren](https://github.com/jznmsl/siren)  
**Area**: LLM Evaluation  
**Keywords**: LLM Evaluation, Adaptive Benchmarking, Winner's Curse, Selection-Aware Inference, Gaussian Multiplier Bootstrap  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benc/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benc/)  

## TL;DR
Addressing the severe optimistic bias known as the "winner's curse" caused by data reuse in adaptive prompt and program search, this paper introduces SIREN, a selection-aware repeated-split reporting protocol with an item-level Gaussian multiplier bootstrap that achieves unbiased procedure-level inference without rerunning the tuner.

## Background & Motivation
Large language model (LLM) benchmarking is rapidly shifting from evaluating static pre-specified prompts toward adaptive prompt and program search. Optimizers such as DSPy, OPRO, and MIPRO iteratively generate instruction variants, select demonstration sets, or tune pipeline parameters against development examples, dramatically expanding the performance frontier of base models on reasoning, coding, and domain-specific tasks. However, under this adaptive paradigm, benchmark instances are no longer merely passive measuring devices; they actively drive the internal optimization loop that determines which system artifact is ultimately reported.

This reuse of evaluation instances introduces a critical inferential tension that current reporting protocols fail to resolve: practitioners care about an operational, procedure-level target—namely, the expected fresh-data generalization performance $\theta_j(B)$ of the full tune-then-deploy pipeline when rerun under an explicit search budget $B$. Standard practice, however, simply reports the ex-post winning artifact that happened to score highest on the observed development instances. Because empirical maxima over finite samples naturally capitalize on positive measurement noise (scaling as $\mathcal{O}(\sqrt{2\log K / M})$), naive best-of reporting suffers from an acute winner's curse. This selection-induced optimism not only inflates reported accuracies, but frequently flips system comparisons and fabricates advantages for systems that merely searched over larger candidate spaces. Existing budget-aware methods like PromptEval, which impute fixed prompt-pool ratings via Item Response Theory (IRT), fail to target the post-search reporting rule and swing between severe shrinkage underestimation and naive extreme-value bias.

This paper tackles this gap by shifting the inferential estimand from the single observed winner to the entire budgeted tune-then-deploy procedure. **The core idea is to freeze the post-search candidate shortlist, decouple splitwise smooth selection from held-out evaluation across repeated partitions, and derive a first-order item-level linearization whose Gaussian multiplier bootstrap yields simultaneous inference over the entire budget grid without rerunning the upstream tuner.**

## Method

### Overall Architecture
SIREN (Selection-aware Inference for Repeated-split EvaluatioN) operates as a principled post-search reporting layer over a pre-specified budget grid $\mathcal{B} = \{b_1, \dots, b_L\}$. The protocol proceeds in four unified stages:
1. **Shortlist Freezing**: Following the upstream search under budget $B$, the retained candidate configurations are frozen into a static shortlist $\mathcal{A}_j(B) = \{a_{j,B,1}, \dots, a_{j,B,K_{j,B}}\}$. All subsequent statistical inference is strictly conditioned on this completed search stage.
2. **Repeated-Split Scoring and Evaluation**: An independent evaluation pool $W_1, \dots, W_M$ is partitioned into $R$ repeated splits. In each split $r$, a scoring subset $D_r^{\text{score}}$ determines smooth deployment weights over the shortlist, while a disjoint held-out subset $E_r$ evaluates the selected weighting on fresh items.
3. **Split-level Aggregation**: Held-out scores are aggregated across splits via weighted averaging, eliminating sensitivity to any single arbitrary partition.
4. **Multiplier Bootstrap UQ**: Each benchmark item's influence is decomposed via first-order Taylor expansion into held-out evaluation noise and derivative-weighted selection drift. Independent standard Gaussian multipliers then simulate the joint error process across models and budgets simultaneously.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Upstream Search Ends<br/>Raw candidate outputs"] --> B["1. Shortlist Freezing<br/>Lock candidate set per budget"]
    B --> C["2. Repeated Partitioning<br/>Split into scoring and held-out sets"]
    C --> D["3. Smooth Selector Weighting<br/>Softmax adaptive weight mapping"]
    D --> E["4. Cross-Split Aggregation<br/>Compute procedure-level point estimate"]
    E --> F["5. Item-Level Linearization<br/>Decouple evaluation and selection noise"]
    F --> G["6. Multiplier Bootstrap<br/>Simultaneous bands and hypothesis testing"]
```

### Key Designs

**1. Candidate Shortlist Freezing: Bounding Open-Ended Search into a Tractable Inferential Carrier**  
Directly resampling unrestricted, multi-step LLM search algorithms inside a bootstrap loop is computationally prohibitive. SIREN conditions all downstream statements on the completed tuning stage $\mathcal{F}^{\text{tune}}$, freezing the candidate pool into a bounded shortlist $\mathcal{A}_j(B) = \{a_{j,B,1}, \dots, a_{j,B,K_{j,B}}\}$. This formal conditioning transforms an intractable algorithmic search process into valid post-selection inference over a well-defined hypothesis set, enabling exact asymptotic analysis.

**2. Repeated Scoring-and-Holdout Splitting: Decoupling Selection Evidence from Generalization Evaluation**  
To break the spurious correlation of evaluating an artifact on the exact data used to select it, SIREN draws $R$ independent partitions of the benchmark pool $\{1, \dots, M\}$. In each split $r$, the scoring set $D_r^{\text{score}}$ (fraction $\rho_{\text{score}}$) and held-out set $E_r$ (fraction $\rho_{\text{eval}}$) are disjoint:
$$S_{r,j,k}(B) = \frac{1}{|D_r^{\text{score}}|}\sum_{i \in D_r^{\text{score}}} Z_j(W_i, a_{j,B,k}, \xi^S_{irjk}), \quad T_{r,j,k}(B) = \frac{1}{|E_r|}\sum_{i \in E_r} Z_j(W_i, a_{j,B,k}, \xi^T_{irjk})$$
Selection scores $\widehat{S}_{r,j}(B)$ determine splitwise deployment weights $\widehat{q}_{r,j}(B)$, while held-out scores $\widehat{T}_{r,j}(B)$ measure fresh-data performance $\widehat{Y}_{r,j}(B) = \widehat{q}_{r,j}(B)^\top \widehat{T}_{r,j}(B)$. The final point estimator aggregates across splits: $\widetilde{\theta}_{j,R}(B) = \sum_{r=1}^R \omega_r \widehat{Y}_{r,j}(B)$. This dual structure prevents positive extreme-value measurement noise from leaking into reported scores.

**3. Smooth Stabilized Selector: Preventing Asymptotic Collapse under Near Ties**  
Standard benchmarking relies on discontinuous hard argmax selection. However, theoretical and empirical analyses reveal that when the top candidates exhibit near-identical qualities (the near-tie regime), the subgradient of the argmax map is zero almost everywhere, causing the asymptotic expansion to drop the selection-jump variance and inducing a severe drop of over 5.2 percentage points in bootstrap coverage. SIREN resolves this nonregularity by adopting a twice continuously differentiable selector $g_{j,B}: \mathbb{R}^{K_{j,B}} \to \Delta^{K_{j,B}}$ with uniformly bounded derivatives, instantiated as a temperature-scaled softmax:
$$\widehat{q}_{r,j}(B) = \text{Softmax}\left(\frac{\widehat{S}_{r,j}(B)}{\tau}\right)$$
This ensures that small sample variations in scoring sets smoothly modulate deployment weights, satisfying the regularity conditions required for a valid Central Limit Theorem.

**4. Item-Level First-Order Linearization: Decomposing Dual Sources of Uncertainty**  
To capture the variance of $\widetilde{\theta}_{j,R}(B)$ without rerunning the search or resampling splits, SIREN develops a first-order Taylor expansion around the population means, mapping the error directly onto individual benchmark items $W_i$:
$$\psi_{i,j,B,M} = \sum_{r=1}^R \omega_r \left[ q_{r,j,M}(B)^\top \Gamma^T_{i,r,j,M}(B) + t_{r,j,M}(B)^\top Dg_{j,B}(s_{r,j,M}(B)) \Gamma^S_{i,r,j,M}(B) \right]$$
The first summand represents direct held-out evaluation noise. The second summand, weighted by the Jacobian $Dg_{j,B}$, captures the first-order selection impact: how inclusion of item $W_i$ in a scoring set perturbs the final deployment weights. Under this representation, the joint scaled error vector over the entire budget grid converges to a mean-zero Gaussian law: $\sqrt{M}(\widetilde{\theta}_{j,R}(B) - \theta_{j,M}^{\text{RS}\mid\mathcal{G}}(B)) \rightsquigarrow \mathcal{N}(0, \Omega)$.

**5. Joint Gaussian Multiplier Bootstrap: Zero-Rerun Simultaneous Inference**  
SIREN constructs sample-plug-in contribution vectors $\widehat{\boldsymbol{\Psi}}_{i,M} = \{\widehat{\psi}_{i,j,B,M}\}_{j\le N, B\in\mathcal{B}}$ and draws i.i.d. standard Gaussian multipliers $\zeta_1, \dots, \zeta_M \sim \mathcal{N}(0, 1)$ to form the joint process:
$$\widehat{G}_{j,B}^* = \frac{1}{\sqrt{M}} \sum_{i=1}^M \zeta_i \left( \widehat{\psi}_{i,j,B,M} - \bar{\widehat{\psi}}_{j,B,M} \right)$$
Crucially, using the same scalar multiplier $\zeta_i$ for item $W_i$ across all systems $j$ and budgets $B$ perfectly preserves the cross-system and cross-budget covariance structures induced by evaluating the shared benchmark pool. Consequently, practitioners can compute simultaneous confidence bands and perform hypothesis tests on equal-budget and cross-budget gains via simple vector dot products, eliminating the need to rerun pipelines.

## Key Experimental Results

### Main Results
The authors evaluate SIREN on MMLU-Pro Math and Law across 11 open-weight instruction-tuned LLMs (including Qwen2.5/3, Llama3.1, Yi-1.5, InternLM, GLM-4, and Mistral variants) and 2 optimizers (Random Search and DSPy) under a 4-point token budget grid $\mathcal{B}=\{500\text{K}, 1.5\text{M}, 3\text{M}, 6.5\text{M}\}$. The finite-sample procedure-level target $\theta^\star$ is calculated via 10,000 Monte Carlo replications.

Table 1 summarizes directional agreement (number of cells correctly identifying whether the tuned procedure outperforms the default pipeline, out of 44 total cells) and mean signed bias (in percentage points) across methods:

| Domain / Tuner | Metric | M1 (Naive Max) | M2 (M1 + Wald) | M3 (Single Holdout) | M4 ($R$-Split $t$-CI) | SIREN (Ours) |
|---|---|---|---|---|---|---|
| **Math - Random Search** | Directional Agreement (dir)<br/>Mean Bias (pp) | 37/44<br/>+1.37 | 37/44<br/>+1.37 | 35/44<br/>+1.62 | 29/44<br/>+2.16 | **42/44**<br/>**+0.04** |
| **Math - DSPy** | Directional Agreement (dir)<br/>Mean Bias (pp) | 34/44<br/>+1.43 | 34/44<br/>+1.43 | 31/44<br/>-0.37 | 39/44<br/>+0.67 | **43/44**<br/>**-0.05** |
| **Law - Random Search** | Directional Agreement (dir)<br/>Mean Bias (pp) | 15/44<br/>+1.90 | 15/44<br/>+1.90 | 20/44<br/>+1.73 | 27/44<br/>+1.17 | **42/44**<br/>**+0.08** |
| **Law - DSPy** | Directional Agreement (dir)<br/>Mean Bias (pp) | 40/44<br/>+1.01 | 40/44<br/>+1.01 | 35/44<br/>+0.43 | 40/44<br/>+0.08 | **40/44**<br/>**-0.20** |

Naive reporting baselines (M1 and M2) display a persistent upward bias (up to +1.90 pp), causing disastrous directional failure in Law - Random Search (15/44, worse than random coin tosses due to spurious winner inflation). M3 and M4 reduce direct item reuse but remain distorted by hard argmax selection noise (up to +2.16 pp bias). SIREN reduces signed bias to between -0.05 pp and +0.08 pp, achieving near-perfect directional consistency (42/44, 43/44).

### Ablation & Comparison Studies
Against PromptEval (an external baseline using Rasch IRT matrix completion), SIREN was benchmarked across observation fractions $f \in [0.05, 1.00]$ on MMLU-Pro Math + DSPy (Table 5 summary):

| Evaluation Method | 500K Budget (dir / bias) | 1.5M Budget (dir / bias) | 3M Budget (dir / bias) | 6.5M Budget (dir / bias) |
|---|---|---|---|---|
| PromptEval ($f=0.05$) | 3/11 (-8.37) | 3/11 (-8.75) | 3/11 (-8.15) | 3/11 (-8.29) |
| PromptEval ($f=0.10$) | 3/11 (-5.20) | 4/11 (-4.69) | 5/11 (-4.59) | 5/11 (-4.76) |
| PromptEval ($f=0.20$) | 9/11 (+1.49) | 8/11 (+1.70) | 8/11 (+1.93) | 8/11 (+1.71) |
| PromptEval ($f=0.60$) | 9/11 (+1.62) | 8/11 (+1.60) | 8/11 (+1.48) | 8/11 (+1.52) |
| PromptEval ($f=1.00$, M1 limit) | 10/11 (+1.37) | 8/11 (+1.52) | 8/11 (+1.49) | 8/11 (+1.33) |
| **SIREN (Ours)** | **10/11 (-0.09)** | **11/11 (-0.03)** | **11/11 (-0.05)** | **11/11 (-0.03)** |

Controlled simulation studies (Study A–C) further confirm SIREN's foundational statistical properties:
1. **Bootstrap Calibration**: At $M \ge 500$, empirical 95% CI coverage tracks nominal values within 0.4 pp (94.6%–95.2%), and CI widths scale precisely at the theoretical rate $M^{-1/2}$ (log-log slope -0.510 to -0.520).
2. **Hard-Selection Breakdown**: At an artifact margin of $\Delta=0.20$, hard argmax coverage collapses to 89.8% due to missing the discontinuous selection jump variance (underestimating true standard deviation by ~15%), whereas smooth selection maintains calibrated 95.2% coverage.
3. **Spurious Ranking Under Unequal Search Effort**: When comparing two systems with identical underlying quality where System A tests 50 candidates and System B tests 3 candidates, naive same-data reporting falsely crowns System A as the winner in 94.0% of trials (fabricating a +2.5 pp gap). In contrast, SIREN's joint confidence bands overlap in 100% of trials, correctly reporting parity.

### Key Findings
- **The winner's curse alters real deployment decisions**: In borderline cases (e.g., Yi-1.5, Mistral-v0.3), naive winner reporting disguises actual tuning regressions as apparent gains, risking the deployment of inferior configurations.
- **Budget-aware prompt scoring cannot resolve selection bias**: PromptEval faces an inherent dilemma—sparse observation severely underestimates true capabilities due to shrinkage (-8.75 pp bias), while dense observation converges back to naive winner optimism (+1.52 pp bias).
- **Extreme computational efficiency**: By replacing brute-force bootstrap retraining with a closed-form influence function, SIREN executes a 2,000-draw multiplier bootstrap in 7.5 ms (at $M=500$), delivering a $37.6\times$ speedup over nonparametric item bootstrapping and a $\sim 10^5\times$ speedup over IRT model fitting.

## Highlights & Insights
- **Reframing the benchmark objective**: The paper incisively shifts the evaluation target from retrospective artifact tracking to operational procedure-level inference, addressing a widespread conceptual flaw in LLM evaluation.
- **Decoupled influence function formulation**: The mathematical decomposition of item influence into held-out measurement error and Jacobian-projected selection drift is elegant, transparent, and computationally transformative.
- **Broad cross-domain applicability**: The methodology transfers immediately beyond prompt tuning to RLHF/RLAIF Best-of-$N$ policy inference, agent program compilation, hyperparameter search, and competitive benchmark leaderboard auditing.

## Limitations & Future Work
- **Conditioning on the frozen shortlist**: Statistical guarantees are conditioned on the retained shortlist $\mathcal{A}_j(B)$. If the upstream search fails to discover viable candidates, SIREN reliably characterizes only that deficient shortlist rather than the unconstrained search frontier.
- **Softmax temperature trade-offs**: The temperature parameter $\tau$ presents a trade-off: overly large $\tau$ dilutes high-performing candidates toward a uniform average, while overly small $\tau$ risks near-tie nonregularity in finite samples. Future work could investigate data-adaptive temperature calibration.

## Related Work & Insights
- **vs PromptEval (Polo et al., NeurIPS 2024)**: PromptEval assumes a fixed, pre-specified prompt pool and optimizes evaluation budgets via matrix completion. In contrast, SIREN addresses endogenously generated candidates produced by data-driven optimizers, tackling the post-selection bias directly.
- **vs ReliableEval / Prompt Risk Control (Lior et al., 2025; Zollo et al., 2024)**: ReliableEval measures stochastic sensitivity to paraphrase perturbations, while Prompt Risk Control provides conservative risk bounds. SIREN provides point-exact expectations and simultaneous two-sided confidence bands for budgeted tuning workflows.
- **vs Classical Post-Selection Inference (Fithian et al., 2014; Berk et al., 2013)**: While classical PoSI focuses on linear model selection and LASSO coefficients, SIREN innovatively bridges influence functions, repeated data splitting, and multiplier processes for black-box LLM optimization pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering formalization and solution of the winner's curse in adaptive LLM benchmarking]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [11 open-weight models, 2 tuner families, 2 rigorous benchmarks, and detailed DGP simulations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Impeccable statistical rigor, crystal-clear conceptual motivations, and flawless experimental logic]
- Value: ⭐⭐⭐⭐⭐ [Provides an essential, plug-and-play statistical foundation for reliable LLM and agentic system evaluation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Towards Reliable LLM Evaluation: Correcting the Winner's Curse in Adaptive Benchmarking](towards_reliable_llm_evaluation_correcting_the_winners_curse_in_adaptive_benchma.md)
- [\[NeurIPS 2026\] Hidden Measurement Error in LLM Pipelines Distorts Annotation, Evaluation, and Benchmarking](hidden_measurement_error_in_llm_pipelines_distorts_annotation_evaluation_and_ben.md)
- [\[NeurIPS 2026\] TSNBench: Benchmarking LLM Proficiency in Time-Sensitive Networking](https://en.papernotes.org/NeurIPS2026/llm_evaluation/tsnbench_benchmarking_llm_proficiency_in_time-sensitive/)
- [\[NeurIPS 2026\] Efficient Evaluation of LLM Performance with Statistical Guarantees](efficient_evaluation_of_llm_performance_with_statistical_guarantees.md)
- [\[NeurIPS 2026\] Celeus: Certifiable and Efficient LLM Evaluation via e-Processes](celeus_certifiable_and_efficient_llm_evaluation_via_e_processes.md)

</div>

<!-- RELATED:END -->
