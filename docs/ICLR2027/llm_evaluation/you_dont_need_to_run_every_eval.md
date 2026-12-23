---
title: >-
  [Paper Note] You Don't Need to Run Every Eval
description: >-
  [ICLR 2027][LLM Evaluation][Matrix Completion] BenchPress models a sparse 84x133 frontier LLM score matrix as rank-2 in logit space via Bias ALS, recovering held-out scores to 4.63 MedAE at 100% coverage and full scorecards to 3.93 MedAE from five probes.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Matrix Completion
  - Low-Rank Structure
  - Evaluation Efficiency
date: 2026-12-19
content_hash: fee5d4745447bd43
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/you_dont_need_to_run_every_eval/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/you_dont_need_to_run_every_eval/) for clean math rendering, diagrams, and cross-venue search.

# You Don't Need to Run Every Eval

**Conference**: ICLR 2027  
**arXiv**: [2606.24020](https://arxiv.org/abs/2606.24020)  
**Code**: [https://github.com/microsoft/benchpress](https://github.com/microsoft/benchpress)  
**Area**: LLM Evaluation  
**Keywords**: LLM evaluation, matrix completion, low-rank structure, probe selection, prediction reliability  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/you_dont_need_to_run_every_eval/](https://en.papernotes.org/ICLR2027/llm_evaluation/you_dont_need_to_run_every_eval/)  

## TL;DR
Compiling a curated public score matrix of 84 frontier models across 133 benchmarks reveals an effectively rank-2 geometry, which the authors exploit in BenchPress—a logit-space rank-2 Bias-decomposed ALS predictor that recovers held-out scores to 4.63 MedAE at 100% coverage, reconstructs full scorecards to 3.93 MedAE from just five probe benchmarks, and pairs every prediction with a hybrid reliability score and conformal interval.

## Background & Motivation
Evaluating large language models has become a major operational bottleneck. Frontier releases routinely publish 40 or more benchmark rows (40 for Qwen3.5, 43 for Kimi K2.5), and those public tables represent only a fraction of the runs executed internally across checkpoints, ablations, and post-release user comparisons—each full sweep costing thousands of dollars and days of compute. Yet benchmark scores are far from independent: strong coding and agentic scores such as SWE-bench Verified co-vary tightly with competition-math benchmarks like AIME and MATH-500, and prior analyses on HELM and Open LLM Leaderboard have repeatedly surfaced low-dimensional capability factors.

Existing evaluation-compression methods still fall short for general public scorecards. Fixed-panel approaches such as MixEval, Atari-5, and Observational Scaling Laws (OSL) require a pre-specified, densely observed block of input benchmarks to predict selected downstream targets, which breaks down on real public records where missingness is severe and highly non-uniform (popular models and popular benchmarks cluster together while the long tail is nearly empty). Item-level subsampling methods such as MetaBench, tinyBenchmarks, and Anchor Points compress individual benchmarks via item response theory or per-example correlations, but they require instance-level pass/fail logs across many models rather than aggregate public scores. Practitioners instead face a more open-ended question: given a new model and whatever arbitrary subset of benchmark scores happens to be available, can we predict all remaining scores accurately and know in advance which predictions are safe to trust?

By curating and canonicalizing a frontier-era public score matrix, this paper shows that cross-benchmark variation is governed primarily by two latent factors—general capability and domain lean. **Core idea: formulate cross-benchmark score prediction as rank-2 bias-decomposed matrix completion in logit space (BenchPress), then build greedy budgeted probe selection and a hybrid reliability layer on top so teams can run a few cheap probes, infer the rest, and only execute real evaluations on high-risk cells.**

## Method

### Overall Architecture
BenchPress operates on a sparse, heterogeneous model–benchmark score matrix and predicts every unobserved entry at 100% coverage without fixing input or target benchmarks in advance. The pipeline progresses through four stages: first, public release reports and leaderboards are crawled, deduplicated into canonical model and benchmark views, and density-filtered into a clean analysis matrix; second, percentage-scale scores undergo logit transformation and per-column standardization before rank-2 Bias-decomposed Alternating Least Squares (Logit Bias ALS) completes the matrix and maps predictions back to raw score scales; finally, the fixed predictor powers both greedy probe-set selection under evaluation budgets and a hybrid reliability estimator that outputs per-cell risk scores, calibrated trust probabilities, and conformal prediction intervals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public Eval Records<br/>reports + leaderboards"] --> B["Score Matrix Curation & Rank-2 Geometry<br/>canonicalization + density filtering"]
    B --> C["Logit-Space Rank-2 Bias ALS<br/>logit transform + bias removal + completion"]
    C --> D["Budgeted Probe Selection<br/>greedy high-signal benchmark subsets"]
    C --> E["Hybrid Reliability & Conformal Layer<br/>ensemble spread + matrix support"]
    D --> F["Low-Cost Scorecard Recovery & Ranking"]
    E --> F
```

### Key Designs

**1. Score Matrix Curation & Rank-2 Geometry: Eliminating measurement redundancy to expose two real latent axes**

Raw public evaluation records suffer from two structural distortions: near-duplicate model settings (such as multiple reasoning-effort tiers of the same model) or benchmark variants make prediction artificially trivial, while long-tail models and niche benchmarks leave the raw audit pool of 188 models × 316 benchmarks only 7.6% filled. The authors resolve multi-source conflicts via a strict provenance hierarchy (release blog > system card > technical report > Hugging Face model card > primary leaderboards), retain exactly one canonical configuration per model and one canonical column per benchmark family, and iterate minimum-observation filtering (at least 15 benchmarks per model and 8 models per benchmark). This yields an 84 × 133 matrix with 2,604 observed cells (23.3% fill) across 13 providers and 14 benchmark categories.

Two independent diagnostics establish that this curated matrix is effectively rank-2. Sweeping truncation rank in Soft-Impute minimizes held-out Median Absolute Percentage Error (MedAPE) at rank 2 in both raw and logit spaces—a result that persists when holding out newer models from older training models. Complementarily, mean-centered SVDs on the largest fully observed submatrices show that two singular components explain over 90% of variance across every shape (97.6% on 4×42, 91.2% on 7×11, 95.0% on 10×7, and 95.9% on 13×6). Inspecting the SVD of the rank-2 completed matrix shows that PC1 loads all 133 benchmarks with the same sign and tracks general capability (Spearman 0.893 with mean z-scored observed performance), whereas PC2 splits domains with mixed signs—placing long-context and coding benchmarks (e.g., MRCR v1, BigCodeBench) on one pole and agentic-search and competition math (e.g., xbench-DeepSearch, HMMT Feb 2026, AIME 2026) on the other.

**2. Logit-Space Rank-2 Bias ALS: Linearizing bounded scores for full-coverage matrix completion**

Most benchmark scores live on $[0,100]$, where strong models saturate near the ceiling on easy suites and pile up near the floor on hard ones, violating linear low-rank assumptions. Meanwhile, local regression baselines (BenchReg and ModelReg) achieve low error on well-supported cells but refuse to predict when fewer than five shared observations exist, leaving 15%–40% of cells blank. BenchPress addresses both issues with a four-step pipeline: apply a logit transform $\log(s/(100-s))$ to percentage-scale benchmarks (clipping endpoints slightly while leaving unbounded metrics such as Codeforces Rating and Chatbot Arena Elo untransformed), standardize each benchmark column to zero mean and unit variance, run rank-2 Bias-decomposed ALS in the standardized space, and invert standardization and the sigmoid transform back to $[0,100]$.

Bias ALS explicitly separates the global score level, model-specific offset, and benchmark difficulty offset so that the low-rank factors $U \in \mathbb{R}^{M\times 2}$ and $V \in \mathbb{R}^{B\times 2}$ only need to capture residual model–benchmark interactions:

$$\hat{x}_{mb} = \bar{x} + (\bar{x}_{m\cdot} - \bar{x}) + (\bar{x}_{\cdot b} - \bar{x}) + (UV^\top)_{mb}$$

Each alternating update solves a closed-form ridge regression over observed entries $\Omega$ with default rank $R=2$ and regularization $\lambda=0.1$, averaged across 10 random initializations to avoid local minima. Across a systematic 7 × 12 grid of 84 transform–method combinations, Logit Bias ALS emerges as the strongest full-coverage predictor, virtually matching the error of partial-coverage regression methods while predicting every missing cell.

**3. Budgeted Probe Selection: Recovering full scorecards from five high-signal benchmarks**

Because 127 of 132 comparable benchmarks already have a neighbor with $|r| \ge 0.85$ (median best-neighbor correlation 0.97), running every benchmark is unnecessary for estimating a model's profile. BenchPress constructs compact probe suites via forward greedy selection: starting from an empty set, each step tests every remaining candidate benchmark by keeping only the candidate probe prefix visible for each target model, completing the rest of the matrix with Logit Bias ALS, and retaining the benchmark that minimizes pooled MedAE or MedAPE across all observed cells.

To reflect practical compute constraints, a cost-aware variant restricts candidates to a 25-benchmark low-cost allowlist. Under both policies, greedy selection prioritizes reasoning and math benchmarks (such as GPQA Diamond, MMLU-Pro, MATH-500, and AIME) that cleanly anchor the primary capability axis. Exhaustive checks confirm greedy selection is nearly optimal: over the pruned top-30 unrestricted pool ($\binom{30}{5}=142{,}506$ subsets), exact search returns the exact same five probes as greedy (MedAE 3.926), and over all $\binom{25}{5}=53{,}130$ low-cost five-probe subsets, exact search improves MedAE by only 0.08 points (4.465 vs. 4.549).

**4. Hybrid Reliability & Conformal Layer: Flagging unsafe predictions before running an evaluation**

Point predictions alone cannot support evaluation triage because per-model prediction error varies by roughly 40× across the matrix. The authors run 32 non-parametric hypothesis tests across 7 benchmark-side and 9 model-side factors (Spearman rank tests for observational features, paired Wilcoxon signed-rank tests for matrix ablations, with Benjamini-Hochberg FDR control at $\alpha=0.01$). Eight factors remain jointly significant under both MedAPE and MedAE: benchmark score spread, benchmark observation count, and strong-neighbor presence on the benchmark side (not category metadata); reasoning-model type, model score level, strong-peer presence, model observation count, and training-anchor recency on the model side (not provider identity).

BenchPress combines these matrix-support signals with ensemble disagreement—measuring spread (standard deviation, MAD, central 80% span, and distance to stack median) across neighboring Logit Bias ALS regularizations ($\lambda \in \{0.01,0.1,1.0\}$) and the top 12 other full-coverage predictors—inside a lightweight hybrid reliability estimator. Trained out-of-fold to predict $\log(1+|\hat{s}-s|)$, the resulting risk score $r$ ranks cells by safety, calibrates via monotone binning into a trust probability, and feeds a leave-fold-out conformal wrapper that multiplies $r$ by the 90th percentile of $|\hat{s}-s|/r$ on training folds to produce calibrated 90% prediction intervals around $\hat{s}$.

### Loss & Training
Logit Bias ALS minimizes the following regularized squared-error objective over observed entries $\Omega$ in the transformed, column-standardized space, alternating closed-form ridge updates for $U$ and $V$ with fixed rank $R=2$, $\lambda=0.1$, and ensemble averaging over 10 random seeds (42–51):

$$\min_{U,V}\sum_{(m,b)\in\Omega}\Bigl[x_{mb}-\bigl(\bar{x}+(\bar{x}_{m\cdot}-\bar{x})+(\bar{x}_{\cdot b}-\bar{x})\bigr)-(UV^\top)_{mb}\Bigr]^2 + \lambda\bigl(\|U\|_F^2+\|V\|_F^2\bigr)$$

For the hybrid reliability estimator, candidate architectures (linear ridge, single-layer ReLU MLPs with 16 or 32 units, and a two-layer 64/32 ReLU MLP) are selected strictly inside each training fold via a 4:1 inner split. Selected MLPs train with Adam (learning rate $3\times 10^{-3}$, $\ell_2$ penalty $10^{-3}$, 15% early-stopping split, up to 500 iterations) on $\log(1+x)$-transformed nonnegative features and targets, followed by out-of-fold conformal scaling.

## Key Experimental Results

### Main Results
Primary evaluation uses the May 2026 84×133 matrix (2,604 observed cells) under a 10-seed × 3-fold per-model 50% holdout (~20,000 test predictions per pair), alongside comparisons against Observational Scaling Laws (OSL), direct GPT-5.5 prompting, the updated August 2026 matrix (129×253), and independently curated HELM (83×207) and Every Eval Ever (653×498) matrices.

| Setting / Matrix | Method | Coverage | MedAPE (%) ↓ | MedAE (pts) ↓ |
|---|---|---|---|---|
| Main matrix (84×133, 50% holdout) | **BenchPress (Logit Bias ALS, r=2, λ=0.1)** | **100%** | **7.77** | **4.63** |
| Main matrix (84×133, 50% holdout) | Probit Bias ALS (r=2, λ=0.1) | 100% | 7.80 | 4.64 |
| Main matrix (84×133, 50% holdout) | Logit ModelReg ($R^2_{\min}=0.3, k=3$) | 72% | 7.75 | 4.69 |
| Main matrix (84×133, 50% holdout) | Probit BenchReg ($R^2_{\min}=0.3, k=7$) | 77% | 7.84 | 4.73 |
| Main matrix (84×133, 50% holdout) | Logit Soft-Impute (r=2) | 100% | 8.49 | 5.10 |
| Main matrix (84×133, 50% holdout) | Logit MLP (2-layer, hidden=32) | 100% | 9.65 | 5.73 |
| Main matrix (84×133, 50% holdout) | OSL (densest-8 capability block) | — | 9.85 | 5.94 |
| Main matrix (84×133, 50% holdout) | GPT-5.5 (blind prompt, 5 peers) | 100% | 7.89 | 4.70 |
| Main matrix (84×133, 50% holdout) | GPT-5.5 (named prompt, 5 peers) | 100% | 5.86 | 3.50 |
| Updated V2 matrix (129×253) | **BenchPress (Logit Bias ALS)** | **100%** | **7.7** | **4.43** |
| External HELM (83×207) | **BenchPress** / Per-benchmark median | 100% | **10.67** / 15.31 | **2.87** / 4.12 |
| External EEE (653×498) | **BenchPress** / Per-benchmark median | 100% | **5.02** / 11.24 | **2.89** / 7.00 |

### Ablation Study
The table below summarizes BenchPress across its three operational evaluations (budgeted scorecard recovery, pairwise ranking preservation, and temporal deployment on newly released models) plus the reliability-estimator ablation.

| Evaluation Axis | Configuration / Regime | Key Metric | Note |
|---|---|---|---|
| Budgeted recovery (5 probes) | Unrestricted greedy (GPQA-D, HLE, Codeforces, MMLU-Pro, ARC-AGI-1) | MedAE 3.93 / MedAPE 6.59% | Identical to pruned top-30 exact exhaustive search |
| Budgeted recovery (5 probes) | Low-cost greedy (GPQA-D, MMLU-Pro, Aider Polyglot, MATH-500, AIME 2026) | MedAE 4.55 / MedAPE 7.60% | Close to low-cost exact exhaustive search (4.47) |
| Pairwise ranking preservation | True score gap ≥ 0 / ≥ 2 / ≥ 5 pts | Accuracy 83.8% / 88.0% / 92.1% | 454,090 comparable model pairs at ≥ 5-pt margin |
| Temporal deployment (27 models) | Train only on pre-release models; reveal $k=1 / 5 / 10$ seeds | MedAE 9.20 / 4.83 / 2.57 | Corresponding MedAPE 15.57% / 8.40% / 5.02% |
| Reliability ablation (out-of-fold) | Hybrid estimator (keep top 20% / 40% / 60% trusted cells) | Selective MedAE 1.83 / 2.51 / 3.10 | Down from 4.63 overall; 90% interval width 27.01 |
| Reliability ablation (out-of-fold) | Ensemble spread only / Matrix support only | 90% interval width 27.43 / 29.18 | Hybrid beats both single-signal variants on ordering and sharpness |

### Key Findings
- **Logit linearization and bias decomposition outperform heavier models**: Across 84 configurations, simple rank-2 Logit Bias ALS (4.63 MedAE) beats the 2-layer MLP (5.73), NMF (6.10), PMF (8.16), and nuclear norm minimization (6.71), and slightly edges out anonymized GPT-5.5 (4.70). Dropping the logit transform (Identity Bias ALS) degrades MedAE from 4.63 to 5.17.
- **Probe selection matters far more than probe count, and cheap probes carry most of the signal**: Cost-aware greedy tracks unrestricted greedy closely across budgets 1–10 while staying far below random selection, because the cleanest anchors along the reasoning axis are already inexpensive to run.
- **Numerical correlation and peer availability—not metadata labels—drive predictability**: Masking same-category benchmarks (H7, $p=0.832$) or same-provider models (H7, $p=0.094$) does not significantly hurt accuracy, whereas removing strongly correlated neighbors ($|r|\ge 0.85$) or peers ($|r|\ge 0.95$) degrades predictions sharply. For new releases, revealing a few seed scores ($k=5$) matters far more than adding older historical models.
- **Small-sample cross-category correlations can be misleading**: High pairwise correlations such as GDPval vs. WideSearch (0.99) can arise from just five overlapping frontier models dominated by PC1 rather than genuine semantic similarity.

## Highlights & Insights
- **Rigorous statistical falsification of what makes scores predictable**: Rather than stopping at empirical completion accuracy, the authors run 16 correlational and interventional hypothesis tests with FDR correction, separating genuine peer/neighbor structure from superficial category or provider labels.
- **A clean diagnostic contrast against frontier LLM predictors**: Testing GPT-5.5 with real names (3.50 MedAE) versus anonymized IDs (4.70 MedAE) isolates prior reputation and memorization from pure numerical inference, showing that a deterministic, zero-inference-cost matrix-completion model matches or beats blind LLM prediction.
- **Turning point estimation into actionable evaluation triage**: Combining predictor disagreement with matrix-support features for selective prediction and conformal intervals turns BenchPress into a practical decision workflow—run five cheap probes first, then spend compute only on flagged high-risk benchmarks. The same low-rank completion + risk-triage recipe transfers naturally to multi-task hyperparameter sweeps, hardware latency matrices, and multi-environment RL evaluation.

## Limitations & Future Work
- **Dependence on nearby peers limits extrapolation to outlier models**: When a new model introduces a genuinely novel capability profile with no close peer in the matrix, BenchPress loses reliability (a regime where explicit scaling approaches like OSL remain better suited); incorporating external metadata such as architecture, scale, and training-mix signals could provide cold-start anchors.
- **Public-score heterogeneity and the boundary of inferability**: Because the matrix mixes vendor reports and third-party leaderboards that vary in prompts, harnesses, and reasoning effort (shifts of 5+ points are common), BenchPress predicts public-record extrapolations rather than controlled single-harness re-evaluations. Equally important, a score being inferable does not make a benchmark obsolete—running evals remains necessary for error diagnosis, contamination auditing, and steering model development.
- **Modality coverage and snapshot-specific rank**: Current experiments focus on text and vision-language benchmarks, leaving speech, robotics, and scientific simulation untested; moreover, rank-2 geometry is an empirical property of the current snapshot, so ongoing monitoring is needed to detect if future agentic or multimodal shifts introduce a third latent factor.

## Related Work & Insights
- **vs Observational Scaling Laws (Ruan et al., 2024)**: OSL derives capability factors from a fixed, densely observed benchmark block to extrapolate downstream targets, excelling at weak-to-strong extrapolation; BenchPress handles highly sparse public matrices (76.7% missing) with arbitrary observed subsets and predicts all 133 benchmarks simultaneously, improving MedAE by 1.31 points (4.63 vs. 5.94) on the curated matrix.
- **vs tinyBenchmarks / MetaBench / Anchor Points (item-level subsampling)**: Item-level methods compress individual benchmarks using per-example pass/fail matrices and IRT; BenchPress operates purely on aggregate scores across benchmarks, making the two lines orthogonal and composable for end-to-end evaluation savings.
- **vs MixEval / Atari-5 (fixed compact suites)**: Fixed suites lock in a static evaluation panel up front and must be redesigned as capabilities shift; BenchPress requires no fixed input set—accepting any subset of observed scores on the fly and refreshing probe recommendations as new matrix snapshots arrive.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly adapts logit-space bias-decomposed matrix completion to sparse frontier LLM scorecards and builds a complete workflow spanning rank diagnostics, budgeted probing, and reliability triage.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 84-pair method grid, 32 FDR-controlled hypothesis tests, strict temporal deployment stress tests, blind vs. named LLM baselines, and multi-matrix validation on V2, HELM, and EEE.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly candid about public-score heterogeneity, small-sample correlation traps, and the distinction between score inferability and benchmark utility.
- Value: ⭐⭐⭐⭐⭐ Directly tackles a costly real-world bottleneck in frontier LLM development, backed by open-source code and a living public score matrix.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges](calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges.md)
- [\[ACL 2025\] CoV-Eval: Can You Really Trust Code Copilots? Evaluating Large Language Models from a Code Security Perspective](../../ACL2025/llm_evaluation/cov_eval_evaluating_llms_from_code_security_perspective.md)
- [\[ACL 2026\] Language Models Don't Know What You Want: Evaluating Personalization in Deep Research Needs Real Users](../../ACL2026/llm_evaluation/language_models_dont_know_what_you_want_evaluating_personalization_in_deep_resea.md)
- [\[NeurIPS 2025\] BLINK-Twice: You See But Do You Observe? A Reasoning Benchmark on Visual Perception](../../NeurIPS2025/llm_evaluation/blink-twice_you_see_but_do_you_observe_a_reasoning_benchmark_on_visual_perceptio.md)
- [\[ACL 2025\] StrucText-Eval: Evaluating LLM's Reasoning on Structure-Rich Text](../../ACL2025/llm_evaluation/structext_eval.md)

</div>

<!-- RELATED:END -->
