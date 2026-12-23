---
title: >-
  [Paper Note] Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?
description: >-
  [ICLR 2027][LLM Evaluation][Benchmark Robustness] Owner-disjoint spectral MIRT and family-DIF recomposition audit showing that 30.9–47.1% of sub-1-point cross-family LLM near ties reverse on 4 of 5 benchmarks despite high global rank correlation.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Benchmark Robustness
  - Differential Item Functioning
  - Multidimensional IRT
date: 2026-12-19
content_hash: dd0ddd27a3508b76
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition/) for clean math rendering, diagrams, and cross-venue search.

# Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?

**Conference**: ICLR 2027  
**arXiv**: [2609.00482](https://arxiv.org/abs/2609.00482)  
**Code**: [https://github.com/qiaoyuan667/near-tie-robustness](https://github.com/qiaoyuan667/near-tie-robustness)  
**Area**: LLM Evaluation  
**Keywords**: LLM evaluation, leaderboard robustness, differential item functioning (DIF), multidimensional item response theory (MIRT), benchmark recomposition  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition/](https://en.papernotes.org/ICLR2027/llm_evaluation/are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition/)  

## TL;DR
This paper introduces an owner-disjoint, family-label-free spectral MIRT audit for benchmark recomposition and demonstrates across five LLM benchmarks that even when global rankings stay tightly correlated ($\tau_b = 0.900\text{--}0.948$), 30.9–47.1% of cross-family near-tied pairs within one percentage point reverse order on four benchmarks—exceeding blueprint-matched random subtests by 16.9–28.6 percentage points ($p = 0.001$).

## Background & Motivation
Static, closed-form LLM leaderboards compress thousands of item-level binary outcomes into a single headline accuracy, frequently separating competing models by less than one percentage point. Such narrow margins are routinely interpreted as decisive evidence of superiority, yet prior studies have shown that leaderboard orderings are sensitive to prompt weighting, distributional assumptions, and evaluation protocols (Siska et al., 2024; Alzahrani et al., 2024), while paired statistical resolution analyses still leave many close comparisons unresolved (Kotawala, 2026).

Testing whether near-tied rankings survive item recomposition faces a methodological tension. Naively dropping items shortens the test, inflating subsampling variance and distorting the benchmark's subject and difficulty profile. Conversely, comparing item-level accuracy across observational model families (Qwen, Llama, Gemma, Mistral/Mixtral, Phi) without adjusting for multidimensional capability confounds genuine skill differences with item-composition effects; selecting items using responses from an evaluated model's own uploader also risks owner-level leakage.

Drawing on differential item functioning (DIF) from psychometrics, this work turns composition robustness into a controlled out-of-sample audit. **Core idea: under two-fold owner-disjoint cross-fitting, adjust for multidimensional response structure via a family-label-free spectral MIRT working model, select low-residual-DIF items with frozen weights that preserve the benchmark's item-group and easiness blueprint, and benchmark the resulting near-tie rank reversals against equally short, blueprint-matched random subtests.**

## Method

### Overall Architecture
Given a benchmark's binary item-by-model response matrix $Y \in \{0, 1\}^{I \times M}$, models are mapped to five observational families (Qwen, Llama, Gemma, Mistral/Mixtral, Phi) via unique name matching, capped at five checkpoints per owner–family pair, and partitioned at the owner level into two disjoint halves. Within the audit half, the pipeline runs family-blind spectral MIRT adjustment, residual family-DIF estimation, and three-round iterative purification with blueprint-preserving weights. The frozen weights then score held-out representative models (the checkpoint nearest each owner–family pair's median full accuracy) in the opposite half, and the halves are swapped so every evaluated model is scored without its owner's responses. Finally, pooled strict rank reversals among different-owner, different-family pairs within one percentage point ($|A_m - A_n| \le 0.01$) are contrasted against 1,000 blueprint-matched random subtests and a suite of follow-up diagnostics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Item-Level Binary Responses<br/>Owner-Disjoint Two-Fold Split"] --> B["Family-Blind Spectral MIRT Adjustment<br/>Nested CV for K + Clipped Offsets"]
    B --> C["Residual Family-DIF Estimation<br/>L2 Logistic Regression + Range Di"]
    C --> D["Iterative Purification & Blueprint-Preserving Weights<br/>Group x Easiness Cells + Restoring Weights"]
    D -->|3 fixed purification rounds| B
    D -->|Frozen weights to opposite fold| E["Blueprint-Matched Random Controls & Diagnostics<br/>1,000 Random Subtests + Discrimination/Specificity Checks"]
    E --> F["Output: Excess Near-Tie Reversals & Diagnostics"]
```

### Key Designs

**1. Family-Blind Spectral MIRT Adjustment: Controlling multidimensional capability without family leakage**

Comparing raw item accuracy across families conflates multidimensional capability differences with item-level family bias, whereas marginal maximum-likelihood MIRT is slow and fragile under non-normal AI model ability distributions and repeated cross-fitting. Within each audit half, the method constructs a standardized working-response matrix using smoothed item success rates, computes a rank-$K$ randomized SVD on the active item subset to obtain model coordinates, and projects all items onto those coordinates to produce clipped capability offsets $\eta_{im}^{(K)} \in [-6, 6]$ logits.

To prevent leakage from either family labels or target-half models, the latent dimension $K \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$ (bounded by the inner fitting matrix's smaller dimension) is chosen via nested cross-validation inside the audit half: 25% of audit owners are held out for validation, items within each metadata group are split evenly between coordinate calibration and evaluation, and the smallest $K^\star$ within one standard error (1-SE rule) of the minimum held-out Bernoulli log loss is selected. Family labels never enter representation learning or dimension selection.

**2. Residual Family-DIF Estimation: Quantifying conditional across-family item shifts**

Holding the spectral offset $\eta_{im}^{(K)}$ fixed, item easiness $b_i$ and residual item-by-family effects $\delta_{i, f(m)}$ are estimated by $L_2$-penalized ($\lambda = 1$) logistic regression with linear predictor $\xi_{im} = \eta_{im}^{(K)} + b_i + \delta_{i, f(m)}$, subject to the zero-sum identifiability constraint $\sum_f \delta_{if} = 0$ for every item. Parameters are optimized via alternating clipped Newton updates that re-center $\delta_{if}$ and absorb the mean shift into $b_i$ after each family sweep.

Each item's residual family dependence is summarized by the across-family range:

$$D_i = \max_f \widehat{\delta}_{if} - \min_f \widehat{\delta}_{if}$$

A large $D_i$ captures systematic separation across observational families conditional on the selected spectral representation; the authors explicitly note that it signals residual family dependence rather than item unfairness or a causal family mechanism.

**3. Iterative Purification & Blueprint-Preserving Weights: Removing DIF contamination while locking benchmark composition**

Because high-DIF items can distort the initial spectral coordinates, the procedure runs three fixed rounds of iterative purification. In each round, spectral MIRT coordinates are refit solely on the current anchor set, all items are projected onto the updated coordinates, and $b_i$ and $D_i$ are re-estimated across all items. Within each metadata-defined item group (e.g., MMLU subjects or BBH tasks), items are sorted by $b_i$ and partitioned into up to four near-equal easiness strata ("blueprint cells"), retaining the lowest-DIF fraction $\alpha$ per cell ($\alpha = 0.50$ primary; $0.30$ and $0.70$ for sensitivity).

After round three, selected anchors in cell $c$ (containing $n_c$ original items and $k_c$ retained anchors) receive frozen cell-restoring weights $w_i = n_c / k_c$ (and $0$ otherwise), guaranteeing $\sum_{i \in c} w_i = n_c$. The weighted anchor score $\widetilde{A}_m = \sum_i w_i Y_{im} / \sum_i w_i$ thus alters residual-DIF composition while preserving the exact joint distribution of item groups and coarse easiness strata.

**4. Blueprint-Matched Random Controls & Diagnostics: Separating targeted sensitivity from subsampling noise**

Shorter subtests naturally increase ranking jitter. To isolate targeted DIF sensitivity, the primary estimand pools strict rank reversals across both held-out target halves for different-owner, different-family pairs with $|A_m - A_n| \le 0.01$ (excluding ties under either rule) to obtain $T_{\mathrm{DIF}}$, and compares it against $R = 1{,}000$ blueprint-matched random subtests that sample the exact same count $k_c$ per cell without replacement using identical restoring weights $n_c / k_c$. Excess reversals and the one-sided randomization $p$-value are defined as:

$$\Delta_{\mathrm{pp}} = 100\left(T_{\mathrm{DIF}} - \operatorname{median}_{1 \le r \le R} T_r\right), \qquad p = \frac{1 + \sum_{r=1}^{R} \mathbf{1}\{T_r \ge T_{\mathrm{DIF}}\}}{R + 1}$$

Four diagnostic suites rule out alternative explanations: (1) discrimination- and reliability-matched controls stratified within each cell by audit-half predicted-logit spread $g_i$; (2) a post-hoc within-family specificity test comparing cross-family minus within-family gaps ($\Delta_{\mathrm{spec}}$) on paired random replicates; (3) nine model-population perturbations (owner caps 1 and 3, score-blind checkpoint selection, conservative lineage filtering, and leave-one-family-out) plus a direct penalized joint logistic MIRT replacement; and (4) cross-half item-signature replication alongside a blinded dual-LLM content audit.

## Key Experimental Results

### Main Results
The audit evaluates five benchmarks from RouterEval: MMLU-Pro (12,032 items / 204 representatives), BBH (5,761 / 497), MMLU (14,042 / 673), HellaSwag (10,042 / 673), and WinoGrande (1,267 / 673). Primary results at the 50% low-DIF anchor fraction and 1-percentage-point near-tie band (Table 1):

| Benchmark | Selected $K$ (2 folds) | Mean $\tau_b$ | Near-Tie Pairs | Low-DIF (%) | Random Median (%) | Excess $\Delta_{\mathrm{pp}}$ (pp) | $p_{\mathrm{rand}}$ |
|------|------|------|------|------|------|------|------|
| MMLU-Pro | 64 / 32 | .924 | 308 | 47.1 | 18.5 | +28.6 | .001 |
| BBH | 128 / 128 | .915 | 2,226 | 42.1 | 25.2 | +16.9 | .001 |
| MMLU | 128 / 128 | .930 | 3,235 | 40.7 | 16.3 | +24.4 | .001 |
| HellaSwag | 16 / 64 | .948 | 4,533 | 30.9 | 11.4 | +19.5 | .001 |
| WinoGrande | 8 / 8 | .900 | 5,574 | 33.8 | 34.7 | -0.9 | .689 |

While global rankings remain strongly correlated ($\tau_b = 0.900\text{--}0.948$, with only 2.5–4.2% of all cross-family pairs reversing), four of five benchmarks exhibit 30.9–47.1% reversals among sub-1-point pairs, exceeding matched-random controls by 16.9–28.6 percentage points (all achieving the minimum attainable $p = 1/1001 = 0.001$). On WinoGrande, the smaller item pool yields a high generic random baseline (34.7%) and no reliable excess (-0.9 pp, $p = 0.689$).

### Ablation Study
The table below consolidates the key control and estimator-sensitivity diagnostics (Tables 4, 5, and 6 in the paper), testing whether the primary effect is driven by discrimination/reliability loss, the spectral approximation, or generic recomposition alone:

| Benchmark | Discrimination-Matched Excess (pp / $p$) | Direct Logistic MIRT Excess (pp / $p$) | Within-Family Excess $\Delta_{\mathrm{within}}$ (pp) | Cross-Family Increment $\Delta_{\mathrm{spec}}$ (pp / $p$) |
|------|------|------|------|------|
| MMLU-Pro | +24.0 (.001) | +23.1 (.001) | +10.5 | +18.0 (.001) |
| BBH | +14.2 (.001) | +7.5 (.001) | +10.2 | +6.7 (.001) |
| MMLU | +21.3 (.001) | +9.2 (.001) | +10.3 | +13.9 (.001) |
| HellaSwag | +18.0 (.001) | +12.0 (.001) | +10.2 | +9.3 (.001) |
| WinoGrande | -0.8 (.683) | +2.7 (.087) | -0.8 | +0.0 (.496) |

In owner-disjoint signature replication (Table 2), all five benchmarks show above-chance stability across halves: median family-wise Spearman $\rho$ spans 0.308–0.589, top-20% high-DIF overlap reaches 31.5–38.5% (vs. 20% chance), and advantaged-family agreement among overlapping top items reaches 44.3–72.5% (all 15 within-cell permutation tests yield $p = 0.002$; Bonferroni-adjusted $p = 0.030$).

### Key Findings
- **Global stability masks local fragility**: High full-leaderboard $\tau_b$ ($\ge 0.90$) does not protect close pairs; excess reversals in the four positive benchmarks persist even when widening the score-gap band up to 5 percentage points (+5.2 to +19.1 pp) and remain substantial across 30% and 70% anchor fractions.
- **Both generic and cross-family components are present**: Within-family near ties show a generic ~10.2–10.5 pp excess on the four positive benchmarks, while cross-family pairs add a further 6.7–18.0 pp specificity increment (all $p = 0.001$). Discrimination-matched controls closely balance $g_i$ (ratio 0.982–1.001), corrected item–total correlation (0.948–0.984), SEM (0.966–1.005), and Cronbach's $\alpha$ ($|\Delta\alpha| \le 1.34 \times 10^{-3}$), yet still leave 14.2–24.0 pp of excess reversals.
- **Robust to population perturbations with no universal family winner**: All four primary-positive benchmarks stay positive and significant ($p \le 0.05$) across all nine population perturbations (owner caps 1/3, lexicographic checkpoint choice, conservative lineage filtering, and leave-one-family-out). Crucially, no family enjoys a consistent advantage across benchmarks—on exact common model populations, Gemma shifts by +2.04 pp on MMLU vs. -0.51 pp on HellaSwag, and Llama shifts by -1.48 pp on HellaSwag vs. +0.14 pp on WinoGrande.
- **Reproducible signatures lack coarse semantic enrichment**: WinoGrande's signatures replicate ($\rho = 0.465$) without producing excess reversals, proving replication alone does not imply ranking instability. In the blinded content audit (250 exact-cell matched pairs annotated independently by GPT-5.5 and GPT-5.4), inter-annotator reliability passes (median Cohen's $\kappa = 0.715$, ordinal Spearman $\rho = 0.800$), but zero of ten binary content axes pass confirmatory enrichment criteria.

## Highlights & Insights
- **Leakage-proof audit protocol**: Splitting cross-fitting folds by model owner rather than checkpoint, selecting latent dimension $K$ without family labels, and freezing cell-restoring weights before scoring held-out models eliminates uploader-level overfitting. This owner-disjoint + blueprint-matched control template is directly reusable for auditing any multi-model benchmark suite.
- **Clean decomposition of reversal drivers**: Pairing cross-family and within-family reversal rates on the exact same random replicates ($\Delta_{\mathrm{spec}}$) alongside discrimination/reliability matching avoids over-attributing all subtest instability to family bias.
- **Disciplined statistical boundaries**: Replacing spectral adjustment with direct penalized joint logistic MIRT confirms the qualitative four-benchmark pattern while transparently showing estimator-dependent effect sizes (e.g., BBH drops from +16.9 pp to +7.5 pp). Likewise, Appendix G's capability-profile overlap diagnostic candidly exposes negligible strict-caliper replacement coverage (0.007% on MMLU), preventing overclaiming capability-equivalent subtests.

## Limitations & Future Work
- **Narrow benchmark format and shared lineage**: All five benchmarks are static, closed-form evaluations drawn from one collection (RouterEval), and MMLU / MMLU-Pro share item lineage rather than serving as fully independent replications; extending to open-ended generation, coding, or LLM-as-a-Judge arenas remains open.
- **Observational family confounding**: Name-based family labels conflate architecture, pretraining corpora, post-training recipes, and uploader practices, so residual family DIF cannot pinpoint a causal training or architectural mechanism.
- **Residual nonlinear capability and uncalibrated annotators**: Neither spectral nor direct logistic MIRT guarantees complete removal of nonlinear or higher-dimensional capability structure, and the blinded LLM content annotators were not calibrated against human experts, leaving finer-grained semantic or contamination explanations unresolved.

## Related Work & Insights
- **vs Liu (2026)**: Prior course work showed DIF-selected BBH pools shift held-out Llama–Qwen group gaps; this paper scales to five benchmarks, enforces owner-disjoint cross-fitting, targets individual sub-1-point model pairs, and introduces blueprint-matched random controls and discrimination/population diagnostics.
- **vs Siska et al. (2024) & BenchHub (Kim et al., 2026)**: These studies demonstrate leaderboard sensitivity to item weighting and benchmark composition, but do not adjust for multidimensional capability to isolate residual family DIF or quantify excess near-tie reversals against composition-matched random subtests.
- **vs Kotawala (2026) & Benchmark² (Qian et al., 2026)**: Kotawala focuses on paired statistical resolution and Qian et al. select subsets using discriminability and within-family inversions; this work shows that even when global rankings appear tightly correlated, targeted composition shifts can flip a large share of sub-1-point cross-family orderings.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combines psychometric DIF, family-blind spectral MIRT, and blueprint-matched random controls into a rigorous audit of near-tie leaderboard stability.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across five benchmarks, thousands of models, 1,000 matched controls, direct logistic MIRT, discrimination matching, nine population perturbations, and a blinded content audit.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear estimand definitions, disciplined statistical reporting, and refreshingly transparent treatment of null results (WinoGrande and content audit) and methodological boundaries.
- Value: ⭐⭐⭐⭐⭐ Provides both strong empirical caution against over-interpreting sub-1-point leaderboard gains and an open-source, reproducible auditing toolkit.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] OGNI-DC: Robust Depth Completion with Optimization-Guided Neural Iterations](../../ECCV2024/llm_evaluation/ogni-dc_robust_depth_completion_with_optimization-guided_neural_iterations.md)
- [\[ACL 2025\] YESciEval: Robust LLM-as-a-Judge for Scientific Question Answering](../../ACL2025/llm_evaluation/yescieval_llm_judge_science.md)
- [\[ACL 2025\] EditInspector: A Benchmark for Evaluation of Text-Guided Image Edits](../../ACL2025/llm_evaluation/editinspector_a_benchmark_for_evaluation_of_text-guided_image_edits.md)
- [\[ICLR 2027\] LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)
- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)

</div>

<!-- RELATED:END -->
