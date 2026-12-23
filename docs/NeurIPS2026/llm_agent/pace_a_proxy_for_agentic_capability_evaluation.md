---
title: >-
  [Paper Note] PACE: A Proxy for Agentic Capability Evaluation
description: >-
  [NeurIPS 2026][LLM Agent][agent evaluation] PACE introduces a framework that constructs a compact proxy benchmark from atomic non-agentic evaluation instances via decoupled SVD leverage and target-relevance selection combined with bootstrap regression, accurately predicting expensive agentic benchmark performances with under 4% MAE using only 100 static questions and slashing evaluation costs by over 99%.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "agent evaluation"
  - "proxy benchmark"
  - "capability prediction"
  - "subset selection"
  - "SVD leverage"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/pace_a_proxy_for_agentic_capability_evaluation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/pace_a_proxy_for_agentic_capability_evaluation/) for clean math rendering, diagrams, and cross-venue search.

# PACE: A Proxy for Agentic Capability Evaluation

**Conference**: NeurIPS 2026  
**arXiv**: [2607.02032](https://arxiv.org/abs/2607.02032)  
**OpenReview**: [https://openreview.net/forum?id=tkOFdQaXLa](https://openreview.net/forum?id=tkOFdQaXLa)  
**Code**: [https://github.com/neulab/pace](https://github.com/neulab/pace)  
**Area**: LLM Agent  
**Keywords**: agent evaluation, proxy benchmark, capability prediction, subset selection, SVD leverage  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/pace_a_proxy_for_agentic_capability_evaluation/](https://en.papernotes.org/NeurIPS2026/llm_agent/pace_a_proxy_for_agentic_capability_evaluation/)  

## TL;DR
PACE introduces a framework that constructs a compact proxy benchmark from atomic non-agentic evaluation instances via decoupled SVD leverage and target-relevance selection combined with bootstrap regression, accurately predicting expensive agentic benchmark performances with under 4% MAE using only 100 static questions and slashing evaluation costs by over 99%.

## Background & Motivation
Tracking progress in large language models has traditionally depended on fast, inexpensive, single-turn static benchmarks such as MMLU, HumanEval, and IFEval. Because these evaluations consist of self-contained questions that can be scored automatically with single model invocations, they form the cornerstone of continuous model development and iterative regression tracking. However, as the focus of the community decisively pivots toward autonomous LLM agents, this evaluation paradigm breaks down. Benchmarks such as SWE-bench, GAIA, and WebArena require models to execute multi-turn planning, interact with environments or external tools, and recover from intermediate mistakes over long horizons. Running full evaluations on these agentic benchmarks demands complex containerized harnesses and can cost thousands of dollars in API credits and days of compute per model, pricing out resource-constrained academic groups and compelling developers to evaluate infrequently or on narrow sample subsets.

Despite the procedural complexity of multi-turn environments, an agent's success fundamentally depends on a set of core atomic abilities, including instruction following, planning, tool calling, code generation, and test verification. Crucially, these underlying capabilities are already measured by inexpensive, standardized non-agentic benchmarks. Yet researchers still resort to running full agent harnesses to compare models, indicating that the predictive link connecting static atomic performance to holistic agentic execution has remained largely unformalized. Prior benchmark compression literature, such as tinyBenchmarks or SparseEval, focuses on subsampling instances within a single target benchmark, failing to bypass the heavy sandbox infrastructure of the target task itself; alternative approaches that recast agent trajectories into multiple-choice formats fundamentally alter the task presentation.

The central angle of attack in this paper is that one does not need to execute target agentic environments to determine model hierarchy: a small, carefully chosen subset of non-agentic atomic instances can accurately proxy target agentic behavior through noise-aware statistical modeling. **Core idea: formulate cross-benchmark agentic performance prediction as budget-constrained subset selection and noise-aware regression, combining SVD leverage scores as a task-agnostic geometric prior with Spearman rank correlation for task-specific relevance, augmented by bootstrap resampling over target instances to achieve high-precision score and pairwise ranking predictions using only ~100 static questions.**

## Method

### Overall Architecture
PACE aims to select a compact subset of source instances $P$ under a strict instance budget $C$ (e.g., $C=100$) from a pool of 19 non-agentic benchmarks spanning 11 core capabilities, and learn a noise-aware predictor on a calibration model set to forecast performance on a target agentic benchmark. The pipeline addresses two complementary objectives: predicting the target absolute mean score (Goal A) and predicting pairwise model preference (Goal B). The complete workflow consists of candidate score matrix aggregation, decoupled dual-track instance selection, bootstrap resampling regularization, and pseudoinverse projection for held-out model evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Candidate Pool & Target Score Matrix<br/>19 non-agentic benchmarks + 4 agentic benchmarks"] --> B["Decoupled Dual-Track Instance Selection<br/>global SVD leverage & local target relevance"]
    B --> C["Bootstrap Resampling Regularization<br/>target resampling to mitigate small-sample noise"]
    C --> D["Pseudoinverse Projection & Model Ensembling<br/>latent space alignment & dual-track prediction"]
    D --> E["Absolute Score & Pairwise Preference Outputs<br/>Goal A regression score & Goal B binary preference"]
```

### Key Designs

**1. Decoupled Dual-Track Instance Selection: Balancing Global Prior and Target Specialization**
In realistic evaluation scenarios, the number of calibration models is dramatically smaller than the total candidate instance pool ($|M_{\text{train}}| \ll |\mathcal{I}|$). Directly fitting high-dimensional regularized sparse linear models like Lasso or Ridge across the full matrix yields extreme in-sample overfitting and severe rank deficiency. PACE circumvents this by strictly decoupling instance selection from regression. By running a thin truncated singular value decomposition (SVD) on the stacked source score matrix $X = U \Sigma V^\top$ ($V \in \mathbb{R}^{|\mathcal{I}| \times n_c}$), it scores candidate instances using two complementary filter-based criteria: geometric importance quantified by SVD leverage $h_i = \sum_c V_{c,i}^2$, which measures the instance's contribution to explaining the overall capability variance of the source pool; and target relevance quantified by absolute Spearman rank correlation $\text{abs}(\rho_i) = \text{abs}(\text{Spearman}(X_{M_{\text{train}}, i}, \bar{y}_{M_{\text{train}}}))$, which measures monotonic alignment with target agentic performance across calibration models.

To capture both signals, PACE constructs two distinct subsets: a Global subset $G$ choosing top-$C_G$ instances ranked by the product score $\sigma_i = h_i \times \text{abs}(\rho_i)$, enforcing global coverage as a prior; and a Local subset $L$ choosing top-$C_L$ instances strictly based on target relevance $\text{abs}(\rho_i)$, followed by fitting a recomputed local SVD basis $V_{\text{loc}}$ over the submatrix $X_L$. Overlapping selections are greedily extended along the ranked lists to satisfy the exact budget $|L \cup G| = C$, harmonizing task-specific discrimination with broad capability representation.

**2. Target Resampling Bootstrap Regularization: Smoothing Target Sampling Noise**
Because evaluating agentic benchmarks is economically and computationally prohibitive, target benchmarks typically contain only a few hundred instances (e.g., GAIA contains 165 instances) across a modest pool of models. Under this double scarcity, the empirical mean $\bar{y}_m = \frac{1}{|T|}\sum_{i=1}^{|T|} y_{m,i}$ is a noisy, discrete estimate of a model's true capability. Directly treating this sample mean as ground-truth supervision causes linear regression weights to drastically underestimate uncertainty and overfit specific target-instance quirks.

PACE introduces bootstrap resampling with replacement over the target benchmark instances: for each calibration model $m$, it generates $B$ empirical bootstrap replicate means $\bar{y}_m^{(b)}$ ($b = 1, \dots, B$). The regression training objective then averages over the full empirical bootstrap distribution rather than anchoring to a single empirical realization, substantially attenuating vulnerability to target-instance sampling fluctuations.

**3. Pseudoinverse Projection and Dual-Track Ensembling: Unified Latent Alignment**
When assessing an unseen model $m^\star \in M_{\text{eval}}$, it cannot participate in the initial SVD factorization. To place it into the identical coordinate space without data leakage, PACE applies Moore-Penrose pseudoinverse transformations to project the unseen model's source instance evaluations into the calibration latent spaces:

$$z_{\text{global}}^\star = X_{m^\star, :}(V^+)^\top, \quad z_{\text{local}}^\star = X_{m^\star, L}(V_{\text{loc}}^+)^\top$$

For Goal A (score prediction), separate regularized linear regressors are evaluated over the local and global representations, and combined via an ensemble convex mixture $\hat{y} = \lambda \hat{y}_L + (1-\lambda)\hat{y}_G$, where $\lambda$ and budget allocations $(C_L, C_G)$ are optimized via held-out cross-validation. For Goal B (pairwise preference), source-score difference vectors are fed into a Bradley-Terry logistic regression model, producing both continuous metric estimates and robust discrete win/loss rankings.

### Loss & Training
The learning process is decomposed into convex optimization objectives. The absolute score predictor (Goal A) minimizes a ridge-regularized mean squared error across all calibration models and bootstrap replicates:

$$\min_{w} \sum_{m \in M_{\text{train}}} \frac{1}{B} \sum_{b=1}^{B} \left( w^\top x_m - \bar{y}_m^{(b)} \right)^2 + \alpha \|w\|_2^2$$

For pairwise preference prediction (Goal B), given any pair of models $(m, m')$, the difference vector $\Delta x = x_m - x_{m'}$ is paired with the binary win label $y_{m, m'} = \mathbb{I}[\bar{y}_m > \bar{y}_{m'}]$, optimizing logistic cross-entropy for the weight vector $w_g$:

$$\min_{w_g} \sum_{m \neq m'} \log \left( 1 + \exp\left( -(2 y_{m, m'} - 1) w_g^\top (x_m - x_{m'}) \right) \right) + \beta \|w_g\|_2^2$$

All critical hyperparameters—the latent dimension $n_c$, regularization penalties $\alpha$ and $\beta$, ensemble coefficient $\lambda$, and budget split ratios—are strictly tuned on the training folds via leave-one-out cross-validation (LOOCV), ensuring no information leakage from the evaluated test models.

## Key Experimental Results

### Main Results
Experiments evaluate 14 frontier models (including GPT-5.2, GPT-5.2 Codex, Gemini 3 Pro/Flash, Claude Opus/Sonnet 4.5/4.6, DeepSeek V3.2, Qwen3 Coder, GLM-4.7, Kimi K2/K2.5, and MiniMax M2.1/M2.5) across 4 agentic benchmarks under strict LOOCV. At a budget of $C=100$ proxy instances, PACE delivers the following performance:

| Target Benchmark | Goal A MAE | Goal A Spearman | Goal A Pearson | Goal B Accuracy |
|---|---|---|---|---|
| GAIA | 5.77% | 0.79 | 0.78 | 83.33% |
| SWE-bench Verified | 2.09% | 0.67 | 0.61 | 78.54% |
| SWE-bench Multimodal | 2.23% | 0.89 | 0.80 | 85.39% |
| SWT-bench | 5.12% | 0.89 | 0.78 | 90.11% |
| **Average** | **3.80%** | **0.81** | **0.74** | **84.37%** |

### Ablation Study
To isolate the quantitative contribution of bootstrap target resampling, the authors compare performance with and without bootstrap pooling while fixing the instance selection and regression pipeline:

| Target Benchmark | No-bootstrap MAE | No-bootstrap Spearman | ΔMAE | ΔSpearman |
|---|---|---|---|---|
| GAIA | 6.45% | 0.71 | -0.68% | +0.08 |
| SWE-bench Verified | 2.75% | 0.39 | -0.66% | +0.28 |
| SWE-bench Multimodal | 3.40% | 0.69 | -1.17% | +0.20 |
| SWT-bench | 5.68% | 0.82 | -0.56% | +0.07 |
| **Average** | **4.57%** | **0.66** | **-0.77%** | **+0.15** |

Furthermore, comparison against joint selection baselines (Lasso and Ridge) confirms severe overfitting in end-to-end setups: while Lasso and Ridge reach near-perfect in-sample MAEs (0.51% and 0.82%), their LOOCV generalization collapses to 5.69% and 5.16% MAE (with Spearman correlations plummeting to 0.46 and 0.76). PACE outperforms both regularized baselines by wide margins across every regularization hyperparameter $\alpha$.

### Key Findings
- **100x Cost Reduction at Matched Quality**: Across all 4 benchmarks and all budgets below saturation, PACE strictly dominates random subsampling of target agentic instances, matching target subsampling accuracy at approximately $1/100$ of the financial and computational cost.
- **Predictable Budget Scaling and Sweet Spot**: Sweeping instance budgets $C \in [25, 500]$ demonstrates graceful scaling: MAE decreases smoothly from 4.02% at $C=25$ to an optimum of 3.30% at $C=400$ before slightly bending upwards at $C=500$ (3.44%) due to parameter over-allocation on small model cohorts. $C=100$ establishes the practical sweet spot between cost and fidelity.
- **Interpretable Capability Signatures**: Disaggregating selected instances provides transparent capability profiles for each target benchmark. GAIA strongly recruits instruction following (IFEval) and multi-step planning (PlanBench). SWE-bench Verified heavily selects multimodal reasoning (VisualPuzzles) and web interaction (VisualWebBench) because elementary code tasks are saturated among frontier models and carry less discriminative signal. SWT-bench selectively samples test generation and planning instances.

## Highlights & Insights
- **Decoupled Filter Selection vs. Joint Sparse Regression**: Decoupling geometric leverage from target correlation avoids catastrophic overfitting on small model populations ($|M| \ll |\mathcal{I}|$), demonstrating that feature filtering with SVD priors generalizes far better than joint Lasso/Ridge fitting.
- **Diagnostic Capability Profiling Without Annotations**: Rather than treating benchmarks as monolithic scores, the learned proxy allocations reverse-engineer the hidden skill prerequisites of complex agent tasks without requiring manual labeling.
- **Actionable Tooling for Continuous Model Development**: Enables fast gatekeeping, checkpoint screening, and intelligent model routing during pretraining and RL alignment before committing to costly full-scale agent rollouts.

## Limitations & Future Work
- **Reliance on Calibration Model Distribution**: PACE assumes that future candidate models share underlying capability correlations with the calibration model pool; radical shifts in architecture (e.g., test-time compute scaling or specialized non-transformer paradigms) may degrade predictive accuracy until new representative models are added.
- **Absence of Cumulative Multi-Turn Failure Dynamics**: Purely static atomic questions cannot replicate long-horizon state drift, context pollution, or flaky container environment crashes that emerge uniquely over dozens of sequential interactive actions.
- **Future Directions**: Exploring adaptive dynamic question generation, causal capability modeling, and expanding PACE to operating system environments and multi-agent coordination.

## Related Work & Insights
- **vs tinyBenchmarks / SparseEval**: While these approaches select subsets from within the target benchmark distribution using item response theory (IRT) or sparse optimization, they still require the original runtime sandbox and multi-turn execution harnesses; PACE completely breaks benchmark boundaries by using external, purely static, single-turn instances.
- **vs APTBench**: APTBench reformulates agent interaction histories into synthetic multiple-choice questions, thereby altering the benchmark format and scoring structure; PACE preserves standard agentic scoring and merely learns an external proxy mapping.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework for cross-task proxy evaluation connecting static atomic capabilities to complex agentic performance.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous LOOCV evaluation across 14 state-of-the-art models, 4 agentic benchmarks, and 19 diverse source tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, clear problem formulation, elegant empirical comparisons, and insightful interpretability analysis.
- Value: ⭐⭐⭐⭐⭐ Drastically democratizes agentic evaluation, offering immediate practical utility for model selection, routing, and iterative training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AM-Bench: A Unified Taxonomy and Evaluation Suite for Agentic Misalignment](https://en.papernotes.org/NeurIPS2026/llm_agent/am_bench_a_unified_taxonomy_and_evaluation_suite_for_agentic_misalignment/)
- [\[NeurIPS 2026\] PACE: Two-Timescale Self-Evolution for Small Language Model Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/pace_two-timescale_self-evolution_for_small_language_model_agents/)
- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome_aligned_search_evaluation_co_training_for_agentic_search.md)
- [\[NeurIPS 2026\] TwinRouterBench: Fast Static and Live Dynamic Evaluation for Realistic Agentic LLM Routing](twinrouterbench_fast_static_and_live_dynamic_evaluation.md)
- [\[AAAI 2026\] With Great Capabilities Come Great Responsibilities: Introducing the Agentic Risk & Capability Framework for Governing Agentic AI Systems](../../AAAI2026/llm_agent/with_great_capabilities_come_great_responsibilities_introducing_the_agentic_risk.md)

</div>

<!-- RELATED:END -->
