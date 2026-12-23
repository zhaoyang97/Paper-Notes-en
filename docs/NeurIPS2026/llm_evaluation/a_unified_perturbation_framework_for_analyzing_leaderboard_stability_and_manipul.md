---
date: 2026-10-29
content_hash: 7f1e80c8b6f5edf9
description: '[NeurIPS 2026][LLM Evaluation][Bradley-Terry Model] A unified influence-based
  perturbation framework for Bradley-Terry leaderboards formalizes match additions,
  drops, flips, and player removals with one-step Newton corrections, enabling quantitative
  stability audits and targeted manipulation across Top-$k$ ranks, Kendall''s $\tau$,
  and confidence intervals.'
tags:
- NeurIPS 2026
- LLM Evaluation
- Bradley-Terry Model
- Influence Functions
- Leaderboard Robustness
- Benchmark Manipulation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/) for clean math rendering, diagrams, and cross-venue search.

# A Unified Perturbation Framework for Analyzing Leaderboard Stability and Manipulation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15761](https://arxiv.org/abs/2605.15761)  
**OpenReview**: [https://openreview.net/forum?id=uUAHsLfCCm](https://openreview.net/forum?id=uUAHsLfCCm)  
**Area**: LLM Evaluation  
**Keywords**: LLM Evaluation, Bradley-Terry Model, Influence Functions, Leaderboard Robustness, Benchmark Manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/)  

## TL;DR
A unified influence-based perturbation framework for Bradley-Terry leaderboards formalizes match additions, drops, flips, and player removals with one-step Newton corrections, enabling quantitative stability audits and targeted manipulation across Top-$k$ ranks, Kendall's $\tau$, and confidence intervals.

## Background & Motivation
Pairwise human preference comparisons aggregated via the Bradley-Terry (BT) model, popularized by platforms like LMSYS Chatbot Arena, have become the central paradigm for benchmarking large language models (LLMs) and driving industry adoption. Because generative quality is open-ended and subjective, crowdsourced votes and LLM-as-a-judge decisions are commonly fitted via maximum likelihood estimation to yield latent skill ratings $\theta$, which the community broadly treats as stable indicators of true model capabilities.

Recent investigations, however, reveal severe vulnerabilities across these benchmarks. Deleting a handful of votes can alter top-ranked models, strategic vote injections allow malicious players to rig ratings, and model deprecation or selective reporting introduces distortions known as the "leaderboard illusion." Yet, existing analyses operate in silos, focusing on isolated perturbation mechanisms (such as sample deletions alone) or single ranking metrics. The community lacks a mathematically principled, unified lens to explain how structured modifications propagate through the M-estimator to local rank shifts, global rank correlations, and statistical uncertainties.

This work addresses this fragmentation by framing dataset modifications as structured interventions within an influence function calculus. **The core idea is to establish a unified influence-based perturbation framework that propagates match-level interventions (Drop, Add, Flip) and player removals through the Bradley-Terry estimator to downstream objectives (Top-$k$ gaps, Kendall's $\tau$, and Fisher-information confidence intervals) with one-step Newton curvature corrections.**

## Method

### Overall Architecture
The framework processes pairwise preference records formatted into symmetric two-row directed blocks and fits a weighted Bradley-Terry M-estimator to obtain latent skill parameters $\hat{\theta}$ and the empirical Hessian $H$. For any downstream scalar leaderboard objective $f(\hat{\theta}(w), w)$, the framework computes first-order influence gradients along both parameter and explicit weight pathways. Candidate match-level actions (Drop, Add, Flip) are screened via one-step Newton (1sN) refinement using Sherman-Morrison leverage scores, while player-level removals employ grouped Newton updates on the remaining comparison graph. The resulting influence scores drive both adversarial vulnerability auditing and defensive active data collection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pairwise Preference Dataset D<br/>Symmetric Two-Row Directed Block Encoding"] --> B["Weighted Bradley-Terry M-Estimator<br/>Fit Latent Skill θ and Hessian H"]
    B --> C["Downstream Leaderboard Objective f(θ, w)<br/>Top-k Skill Gap / Kendall-τ Surrogate / CI Variance Proxy"]
    C --> D["Match-Level Influence Function Expansion<br/>Drop / Add / Flip Atomic Actions"]
    D --> E["One-Step Newton Curvature Refinement (1sN)<br/>Sherman-Morrison Leverage Rescaling h_n"]
    E --> F["Structured Player Removal Extension<br/>Grouped Score Aggregation & Kept-Set Newton Step"]
    F --> G["Dual Application Regimes<br/>Fragility Auditing / Targeted Manipulation & Uncertainty Reduction"]
```

### Key Designs

**1. Unified Influence Propagation across Decoupled Leaderboard Objectives**
Traditional data attribution primarily evaluates parameter sensitivity; this design propagates influence through to concrete leaderboard summary functionals. Given comparisons $z_n = (x_n, y_n)$ with $x_n = e_{i_n} - e_{j_n}$ and match weights $w \in \mathbb{R}^N$, the weighted BT estimator minimizes binary cross-entropy $\hat{\theta}(w) = \arg\min_{\theta: \theta_1=0} \sum_{n=1}^N w_n \ell(z_n; \theta)$. The influence of weight $w_n$ on parameters is $\partial \hat{\theta}(w)/\partial w_n\mid_{w=\mathbf{1}} = -H^{-1} g_n$. For any scalar objective functional $f(\hat{\theta}(w), w)$, its match-level influence combines the implicit parameter trajectory and explicit weight dependency:

$$\mathcal{I}_n^{(f)} := \nabla_\theta f(\hat{\theta}(w), w)^\top \left(-H^{-1} g_n\right) + \frac{\partial f(\hat{\theta}(w), w)}{\partial w_n}$$

For point-estimate Top-$k$ gap objectives $f_{\text{gap}}(\theta) = \theta_i - \theta_j$ and tanh-relaxed global rank correlation surrogates $f_{\tau,T}(\theta;\pi) = \frac{2}{M(M-1)}\sum_{a<b} s_{ab} \tanh\left(\frac{\theta_a - \theta_b}{T}\right)$, the explicit weight derivative vanishes. Conversely, for the local Fisher-information coordinate variance proxy $f_{\text{CI-player}}(m, w) = \hat{\rho}_m^{-2}(w) = \left(\sum_{j\neq m} w_{mj} v_{mj}\right)^{-1}$, the explicit weight derivative is non-zero, capturing how the graph topology directly modulates parameter estimation precision.

**2. Finite-Action Modeling with One-Step Newton (1sN) Curvature Rescaling**
Leaderboard interventions are finite integer decisions rather than infinitesimal shifts. The framework models three elementary actions: Dropping ($w_n: 1 \to 0$), Adding ($w_{\text{new}}: 0 \to 1$), and Flipping ($y_n \to 1-y_n$, combining drop and add). Adding or dropping a comparison alters the local Hessian by a rank-one matrix $\Delta H_n = \pm v_n x_n x_n^\top$, where $v_n = p_n(1-p_n)$. Using the Sherman-Morrison theorem, the framework computes the leverage scalar $h_n = v_n x_n^\top H^{-1} x_n$ and rescales the first-order influence updates via a one-step Newton correction:

$$\Delta \hat{\theta}_{n, \text{1sN}}^{\text{drop}} = \frac{-r_n H^{-1} x_n}{1 - h_n}, \qquad \Delta \hat{\theta}_{c, \text{1sN}}^{\text{add}} = \frac{r_c H^{-1} x_c}{1 + h_c}$$

with residual $r_n = y_n - p_n$. For Flip actions, the feature vector $x_n$ remains unchanged, leaving the local Hessian invariant and eliminating the need for leverage scaling. This 1sN correction avoids the prohibitive cost of refitting convex optimizations after every candidate action while correcting for curvature drift during greedy multi-step searches.

**3. Grouped Newton Refinement for Model Deprecation and Removal**
Retiring or excluding a model removes all incident comparisons $\mathcal{G}_m = \{n: z_n \text{ contains player } m\}$ simultaneously, rendering single-match leverage corrections inaccurate. The framework handles this through a structured two-stage group update. It first applies a first-order group parameter shift $\theta_{\mathcal{G}}^{(1)} = \hat{\theta} - H^{-1} \sum_{n \in \mathcal{G}} s_n$. It then computes the residual score vector $S_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$ and Hessian $H_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$ exclusively over the kept comparisons $\mathcal{K} = \{1,\dots,N\}\setminus \mathcal{G}$, performing one collective Newton step:

$$\theta_{\mathcal{G}}^{(2)} = \theta_{\mathcal{G}}^{(1)} + H_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})^{-1} S_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$$

This formulation enables instant auditing of how deprecating a model impacts the global rank order and Top-10 composition of remaining competitors without running full retraining pipelines.

## Key Experimental Results

### Main Results
The framework was evaluated across seven pairwise comparison datasets encompassing crowdsourced LLM arenas, LLM judges, expert human evaluations, and sports leagues. The normalized dataset-level robustness score $R_{\text{all}} = \frac{1}{3}(R_{\text{Top-1}} + R_{\text{CI}} + R_\tau)$ summarizes resilience across local rank, confidence interval, and global ranking dimensions.

| Dataset | Total Comparisons | Actions to Dethrone Top-1 (Drop) | Actions to Dethrone Top-1 (Flip) | Aggregate Robustness Score $R_{\text{all}}$ | Robustness Verdict |
|---|---|---|---|---|---|
| Arena 55k | 57,477 | 5 (0.01%) | 3 (0.01%) | 0.656 | Highly fragile |
| Arena LLM-Judges | 49,938 | 9 (0.02%) | 6 (0.01%) | 0.656 | Highly fragile |
| MT-Bench | 3,355 | 92 (2.74%) | 46 (1.37%) | **0.662** | Most robust |
| NBA Top-50 | 109,892 | 24 (0.02%) | 15 (0.01%) | 0.659 | Locally sensitive dense graph |
| ATP Top-10 | 278 | 6 (2.16%) | 3 (1.08%) | 0.452 | Globally fragile sparse graph |
| Vision Arena | 29,849 | 50 (0.17%) | 25 (0.08%) | 0.657 | Fragile |
| WebDev Arena | 10,501 | 179 (1.70%) | 12 (0.11%) | 0.455 | Fragile sparse graph |

### Ablation Study
On Chatbot Arena 55k, the study ablated standard point-estimate boundary changes against strict confidence-interval separation (CI-aware, requiring the promoted model's lower CI bound to strictly exceed the displaced model's upper CI bound). It also compared targeted uncertainty reduction against active sampling baselines and audited the impact of removing the most influential player.

| Task / Configuration | Influence-Guided Method (Ours) | Baseline / Comparison (Arena Active / Random) | Quantitative Impact / Note |
|---|---|---|---|
| Top-22 Point-Estimate Boundary Shift (Drop) | 2 actions (0.00%) | Random perturbation > 5% budget without change | Negligible perturbation alters public rank order |
| Top-22 Strict CI-Separated Shift (Drop) | 19 actions (0.03%) | Random perturbation > 5% budget without change | Statistical separation requires ~9.5x more actions |
| Target Model CI Width Change %$\Delta \text{CI}$ (12 Adds) | **-0.72% $\pm$ 0.22%** | Arena Active: -0.54% / Random: -0.01% | Directly optimizing Fisher info outperforms heuristic active sampling |
| Top Influential Player Removal (Drop incident) | Alters ranks of 28 models, max shift of 10 | Replaces 5 Top-10 members (removes 6.2% of matches) | Confirms model deprecation triggers broad rank instability |

### Key Findings
- **Sub-1% interventions dethrone top models**: Across major crowdsourced and LLM-adjudicated leaderboards, modifying or flipping fewer than 10 matches (less than 0.02% of data) consistently alters the Top-1 model. Even under strict CI-separation criteria requiring non-overlapping error bars, fewer than 0.1% targeted edits suffice.
- **Hierarchical efficacy of action types**: Outcome flipping is the most potent action for degrading rank orders, followed by match deletion. In contrast, greedy match addition dominates statistical uncertainty reduction, shrinking trace variance an order of magnitude faster than deletions or random pairings.
- **Graph density and expert curation govern stability**: Expert-annotated benchmarks (MT-Bench) display superior robustness ($R_{\text{all}} = 0.662$), whereas sparse domain-specific platforms (WebDev Arena, ATP Top-10) experience catastrophic Kendall's $\tau$ collapse under minor targeted shifts.

## Highlights & Insights
- **Dual unity of auditing and manipulation**: The mathematical duality of influence functions bridges defensive auditing and offensive manipulation. The very comparisons identified as most dangerous under adversarial flips serve as the most informative candidate matchups for variance reduction in active sampling.
- **Analytic Sherman-Morrison leverage**: Introducing rank-one leverage scaling from logistic regression diagnostics into Bradley-Terry influence modeling eliminates the computational bottleneck of repeated convex optimization during large-scale greedy audits.

## Limitations & Future Work
- **Higher-order divergence under large budgets**: While 1sN corrections capture rank-one curvature shifts, cumulative approximations experience drift when executing hundreds of sequential modifications without intermediate Hessian updates.
- **Unmodeled prompt and annotator dependencies**: The underlying Bradley-Terry model assumes conditionally independent pairwise outcomes, omitting real-world clustering artifacts such as repeated prompt templates, annotator fatigue, and length biases in LLM judges.

## Related Work & Insights
- **vs. Huang et al. (ICLR 2026)**: While Huang et al. pioneered data-deletion influence analysis on LLM leaderboards, this paper establishes a complete action algebra (Add, Drop, Flip, Grouped Player Removal) and extends beyond point-estimate rank gaps to statistical confidence intervals and Kendall's $\tau$.
- **vs. Min et al. (ICML 2025) Omni-rigging**: Min et al. devised heuristic vote rigging for Elo ratings. Under identical streaming conditions, the influence-guided dynamic boundary objective achieves target promotions with approximately 19% fewer interventions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first unified influence-based perturbation algebra for Bradley-Terry ranking systems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-domain evaluation across seven datasets spanning LLMs, VLMs, and competitive sports.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations supported by self-contained proofs and explicit algorithmic specifications.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable diagnostic and defensive foundation for building trustworthy, robust evaluation benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Learning to Align Multi-Faceted Evaluation: A Unified and Robust Framework](../../ACL2025/llm_evaluation/learning_to_align_multi-faceted_evaluation_a_unified_and_robust_framework.md)
- [\[NeurIPS 2025\] Words That Unite The World: A Unified Framework for Deciphering Central Bank Communications Globally](../../NeurIPS2025/llm_evaluation/words_that_unite_the_world_a_unified_framework_for_deciphering_central_bank_comm.md)
- [\[NeurIPS 2026\] How Hard is it to Rig a Benchmark? A Social Choice Analysis of Leaderboard Robustness](https://en.papernotes.org/NeurIPS2026/llm_evaluation/how_hard_is_it_to_rig_a_benchmark_a_social_choice_analysis_of_leaderboard_robust/)
- [\[AAAI 2026\] Gaming the Answer Matcher: Examining the Impact of Text Manipulation on Automated Judgment](../../AAAI2026/llm_evaluation/gaming_the_answer_matcher_examining_the_impact_of_text_manipulation_on_automated.md)
- [\[ACL 2025\] La Leaderboard: A Large Language Model Leaderboard for Spanish Varieties and Languages of Spain and Latin America](../../ACL2025/llm_evaluation/la_leaderboard_spanish.md)

</div>

<!-- RELATED:END -->
