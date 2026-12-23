---
title: >-
  [Paper Note] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting
description: >-
  [ICLR 2027][Time Series][Intervention-Aware Forecasting] WhatIf-Bench introduces 37,665 semi-synthetic tasks across four mechanistic simulators, revealing that frontier LLMs and TSFMs excel on Replay futures (48%-85% skill) but drop sharply on Novel covariate extrapolation (-7%-50%).
tags:
  - ICLR 2027
  - Time Series
  - Intervention-Aware Forecasting
  - Time Series Foundation Models
  - Scenario Analysis
date: 2026-12-19
content_hash: a9ea06ab74ef3666
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/whatif-bench_benchmarking_intervention-aware_time_series_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/whatif-bench_benchmarking_intervention-aware_time_series_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2610.26582](https://arxiv.org/abs/2610.26582)  
**OpenReview**: [https://openreview.net/forum?id=d2mhNurONL](https://openreview.net/forum?id=d2mhNurONL)  
**Area**: Time Series  
**Keywords**: time series forecasting, intervention-aware forecasting, time series foundation models, scenario analysis, extrapolation benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/whatif-bench_benchmarking_intervention-aware_time_series_forecasting/](https://en.papernotes.org/ICLR2027/time_series/whatif-bench_benchmarking_intervention-aware_time_series_forecasting/)  

## TL;DR
WhatIf-Bench introduces a semi-synthetic benchmark of 37,665 controlled tasks built on four mechanistic simulators to evaluate intervention-aware forecasting, showing that frontier LLMs and time series foundation models perform strongly on seen covariate patterns (Replay) yet suffer sharp degradation when extrapolating to unseen covariate values (Novel, dropping from 48%–85% to -7%–50% skill).

## Background & Motivation
Time series foundation models (TSFMs) have recently progressed from univariate zero-shot forecasting to consuming exogenous covariates in-context (e.g., Chronos-2, TimesFM-3, t0-gamma, and TS-ICL), estimating conditional target trajectories $P(\mathbf{X}_F \mid \mathbf{X}_H, \mathbf{Z}_H, \mathbf{Z}_F)$ without task-specific fine-tuning. When future covariates $\mathbf{Z}_F$ are known, this unlocks scenario (what-if) analysis for planning: evaluating how a target system responds under alternative future interventions. Existing benchmarks, however, cannot measure whether models do this reliably. Major suites such as Monash, GIFT-Eval, TSFM-Bench, and TIME are purely univariate, while fev-bench evaluates only on the covariate values that happen to appear in real-world datasets and reports aggregate scores that neither test out-of-range extrapolation nor isolate systematic failure modes.

Evaluating arbitrary what-if scenarios has long been blocked by the fundamental missing-counterfactual problem: real-world datasets record only one realized trajectory, and running controlled A/B interventions on real infrastructure (power grids, data centers, road networks, or water systems) is usually infeasible. Conversely, repeatedly perturbing physical simulators at extreme covariate values causes solver failures, unforecastable regime shifts, or stochastic noise unrelated to the covariates, contaminating error metrics with irreducible noise. With semi-synthetic counterfactual evaluation well established in causal inference and a new wave of covariate-aware TSFMs and reasoning LLMs now available, systematically probing in-context intervention generalization has become both timely and feasible.

The authors combine realistic baseline trajectories from four domain-specific mechanistic simulators with exact closed-form covariate-target relationships grounded in each simulator's documented physics. Over identical histories, they pair a Replay future (repeating seen covariate values) with a Novel future (pushing covariates beyond the historical range) and sweep five difficulty axes independently. **Core idea: construct WhatIf-Bench, a semi-synthetic benchmark grounded in four mechanistic simulators with paired Replay/Novel future interventions and controlled difficulty axes, to diagnose how well TSFMs and LLMs learn covariate effects in-context and extrapolate to unseen what-if scenarios.**

## Method

### Overall Architecture
WhatIf-Bench formalizes intervention-aware forecasting as zero-shot in-context learning: given a scalar target history $\mathbf{X}_H$, historical covariates $\mathbf{Z}_H$, and known future covariates $\mathbf{Z}_F$, a forecaster must separate intrinsic target dynamics from covariate-driven responses and predict the future trajectory $\mathbf{X}_F$ under a new intervention. The benchmark is built through a four-stage pipeline: running four open-source simulators on fixed base configurations to obtain realistic baseline series, imposing closed-form primary and secondary covariate-target relationships, generating paired Replay and Novel tasks across five orthogonal axes, and filtering out weak-signal tasks via a 10% effect verification threshold to yield 37,665 verified tasks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["4 Mechanistic Simulators<br/>OpenDC / GridLAB-D / SUMO / EPANET"] --> B["Semi-Synthetic Baseline & Closed-Form Relations<br/>100 Target Series + Primary/Secondary Covariates"]
    B --> C["Controlled Difficulty Axes & Event Layout<br/># Covariates / # Events / Event Length / Context"]
    C --> D["Paired Future Interventions<br/>Replay (Seen Values) vs Novel (Extrapolation)"]
    D --> E["10% Verification Filter<br/>40,000 → 37,665 Verified Tasks"]
    E --> F["Unified Evaluation & Skill Aggregation<br/>wQL / WAPE Skill vs Naive & Win Rate"]
```

### Key Designs

**1. Semi-Synthetic Baseline & Closed-Form Relations: Combining realistic dynamics with exact counterfactual ground truth**

Real-world logs lack counterfactual ground truth, whereas directly re-running simulators under extreme interventions triggers regime shifts (OpenDC), solver failures (GridLAB-D), coarse responses (SUMO), and stochastic target noise that obscures whether a model actually understands the covariates. WhatIf-Bench decouples these roles: it extracts realistic intervention-free baseline series $y$ from OpenDC (data centers, 22 targets), GridLAB-D (power grids, 11 targets; 10 after filtering), SUMO (road traffic, 30 targets; 29 after filtering), and EPANET (water networks, 37 targets), and imposes deterministic closed-form functions derived from each simulator's documented model to map any multiplicative covariate factor $f$ to the intervened target $y'$.

The imposed relationships span linear, inverse (e.g., per-core CPU utilization scaling as $y' = y/f$ with core count), sublinear, superlinear/exponential (e.g., SUMO traffic delays), asymmetric (e.g., memory reduction triggering page swapping), and piecewise forms, while remaining monotonic across the sampled factor pool so they can be inferred purely from numerical history (LLMs also receive anonymized variable names such as `<target_1>` and `<covariate_1>` to prevent semantic guessing). When an event intervenes on multiple covariates simultaneously, the target first applies its primary covariate response, and each of the $n$ secondary covariates adds a multiplicative or additive update scaled by a fixed importance weight $w_c$ and a joint dampening factor $s = 1/\sqrt{n}$ for $n > 1$, preserving separable per-covariate effects without runaway compounding.

**2. Controlled Difficulty Axes & Event Layout: Isolating where covariate-conditioned forecasting breaks down**

Existing covariate benchmarks report a single aggregate score over fixed dataset conditions, making it impossible to separate failures caused by covariate dimensionality, limited historical evidence, or sequence length. WhatIf-Bench builds every task from bounded-window discrete intervention events, assigning each covariate either a step shape (held constant over the window) or a Gaussian bell shape (ramping to peak factor $f$ at the midpoint and decaying back). Each history follows a clean layout: an event-free observational prefix covering at least the first 40% of the context (exposing intrinsic trend and seasonality), followed by historical events separated by gaps of at least 32 timesteps so the target settles back to baseline, plus a 2% buffer before the forecast horizon.

On top of this layout, the benchmark varies five axes independently: future type (Replay vs. Novel), number of jointly intervened covariates $K \in \{1,2,3,4,5\}$, context/prediction length pairs $C_1$–$C_4$ (from 1024/128 up to ~8k/512–864), event length $\ell \in \{32,64,128,256,512\}$, and number of historical events $E$ (evaluated at both the fewest, 1–2, and the most that fit in context, up to 64). Tasks with limited historical evidence (few events, many covariates) are deliberately retained rather than restricted to strictly identifiable cases, mirroring real scenario analysis where calibrated probabilistic forecasters should widen predictive intervals instead of making overconfident extrapolations.

**3. Paired Future Interventions & 10% Verification Filter: Separating pattern matching from mechanism extrapolation**

To distinguish repeating memorized patterns from genuinely learning covariate mechanisms, each history is paired with two future events that differ only in their future covariate values. A Replay future reuses the covariate factors of a past event in the history, whereas a Novel future pushes covariates outside the observed range: for direct relationships, the Novel factor equals the maximum historical factor plus a uniform offset in $[5,12]$; for inverse relationships, it multiplies the minimum historical factor by a uniform draw in $[0.1,0.5]$, keeping extrapolation distance independent of event count. Within any single event, all active covariates push the target in the same direction so their effects do not cancel out.

Because some targets respond weakly under certain settings, every event in a task must shift the target by at least 10% on average relative to its intervention-free baseline over the event window. Any task containing an event below this threshold is dropped, retaining 37,665 verified tasks out of 40,000 generated candidates (and eliminating insensitive targets such as GridLAB-D's `is_COOL_on`).

**4. Unified Evaluation & Skill Aggregation: Scale-invariant comparison across TSFMs, LLMs, and regression baselines**

Because target magnitudes vary widely across the four simulators, per-task accuracy is measured with scale-invariant weighted quantile loss (wQL, primary probabilistic metric across nine quantiles $0.1$–$0.9$) and weighted absolute percentage error (WAPE, point metric on the median). Following fev-bench, scores are aggregated across tasks using the skill score—the relative error reduction over a fixed naive baseline $\beta$ that repeats the last observed value without using covariates:

$$\mathrm{Skill}_j(\mathcal{S}) = 1 - \exp\!\left(\frac{1}{|\mathcal{S}|}\sum_{\mathcal{T}\in\mathcal{S}} \log\,\mathrm{clip}\!\left(\frac{m_j(\mathcal{T})}{m_\beta(\mathcal{T})}\right)\right)$$

where $\mathrm{clip}(x)=\max(10^{-2},\min(x,10^2))$ bounds extreme task ratios; a skill of 0 matches the naive baseline and 100% denotes perfect forecasts. Average pairwise win rate and skill against a covariate-aware Linear Regression reference are also reported in the appendices. The protocol evaluates six covariate-aware TSFMs, one tabular foundation model (TabPFN-3.5 via TabPFN-TS), two frontier reasoning LLMs (Medium and High effort, prompted via CSV text for median point forecasts only, which places them at a disadvantage under wQL), and three per-step regression baselines.

## Key Experimental Results

### Main Results
Table 3 (aggregated over all 37,665 tasks) and Figure 1 (Replay vs. Novel split) summarize wQL/WAPE skill scores and inference latency per series:

| Model Family | Model | Overall wQL Skill | Overall WAPE Skill | Replay (wQL) | Novel (wQL) | Inf. Time / Series (s) |
|--------------|-------|-------------------|--------------------|--------------|-------------|------------------------|
| Frontier LLM | Claude-Opus-4.8 (High) | **72.5%** | **72.5%** | **84.8%** | **50.3%** | 270.13 |
| Frontier LLM | Claude-Opus-4.8 (Medium) | 70.3% | 70.3% | — | — | 206.29 |
| Frontier LLM | Gemini-3.1-Pro (High) | 70.0% | 70.0% | 84.3% | 42.6% | 355.28 |
| Frontier LLM | Gemini-3.1-Pro (Medium) | 58.2% | 58.2% | — | — | 97.35 |
| Foundation Model | t0-gamma | 64.5% | 58.4% | 77.3% | — | **0.043** |
| Foundation Model | TimesFM-3 | 61.6% | 54.5% | ~75% | ~42% | 0.419 |
| Foundation Model | TS-ICL | 61.3% | 55.3% | 80.4% | 23.6% | 0.083 |
| Foundation Model | Timestral | 59.2% | 52.7% | — | — | 0.048 |
| Foundation Model | TabPFN-3.5 | 50.8% | 42.3% | — | — | 21.26 |
| Foundation Model | Chronos-2 | 50.8% | 42.0% | — | — | 0.067 |
| Foundation Model | TiRex-2 | 46.7% | 36.5% | — | — | 0.079 |
| Regression | XGBoost (untuned) | 42.9% | 42.9% | 65.0% | 6.7% | 0.068 |
| Regression | Linear Regression | 26.2% | 26.2% | 49.0% | -6.7% | 0.002 |
| Regression | Ridge Regression | 25.4% | 25.4% | 47.5% | -6.1% | 0.002 |

Note: Exact Replay/Novel figures are taken from Section 4.2 and Appendix Table 19; TimesFM-3 Replay and Novel values are inferred from the text stating it exceeds XGBoost by 10 and 35 points respectively (⚠️ refer to Figure 1 in the original paper); entries not numerically itemized in text are marked `—`.

### Ablation Study
Beyond overall rankings, the paper breaks down performance by simulator (Appendix Table 17), covariate count, historical event count, and test-set-tuned regression variants (Appendix Table 19):

| Slice / Config | OpenDC (8.8k) | GridLAB-D (4.0k) | EPANET (13.3k) | SUMO (11.6k) | Key Takeaway |
|----------------|---------------|------------------|----------------|--------------|--------------|
| Claude-Opus-4.8 (High) | **75.1%** | **58.7%** | 45.9% | **88.1%** | Leads on 3 simulators; trails top TSFMs on EPANET |
| Gemini-3.1-Pro (High) | 73.0% | 52.4% | 52.0% | 83.7% | Novel skill drops 17.2 pts from $C_3$ to longest context $C_4$ |
| t0-gamma | 58.6% | 58.4% | **59.1%** | 74.6% | Top model on EPANET; highest overall wQL win rate (66.2%) |
| TimesFM-3 | 56.0% | 54.8% | 57.9% | 70.4% | Balanced across domains; matches Claude at $K=5$ Novel |
| XGBoost (plain → best tuned) | 58.2% | 21.4% | 4.6% | 63.9% | Overall 42.9%→51.6%, Replay 72.2%, Novel only 15.8% |
| Linear Reg (plain → best tuned) | 48.8% | 22.4% | -1.7% | 33.7% | Overall 26.2%→32.9%, Novel rises only from -6.7% to 0.2% |

### Key Findings
- **The Replay-to-Novel drop is universal**: Every evaluated model forecasts Replay futures well (48%–85% skill) but drops sharply on Novel futures (-7%–50%). Regression baselines collapse the hardest (XGBoost from 65.0% to 6.7%, Linear Regression to -6.7% below the naive baseline), and even test-set-tuned XGBoost with paired origin-horizon training and target lags reaches only 15.8% on Novel—still below every foundation model. Even Claude-Opus-4.8 (High) loses 34.5 percentage points from Replay (84.8%) to Novel (50.3%).
- **Joint multi-covariate extrapolation reshuffles the leaderboard**: Increasing $K$ from 1 to 5 barely affects Replay skill, yet steadily degrades Novel skill for every model. At $K=1$, Claude-Opus-4.8 (High) and Gemini-3.1-Pro (High) dominate Novel futures at 75%, but by $K=5$ they plunge to 19% and 15%, falling behind t0-gamma (27%) and tying with TimesFM-3 (19%). Meanwhile, TS-ICL holds ~80% across all $K$ on Replay yet drops to -12% on $K=5$ Novel.
- **More historical events boost Novel extrapolation, with notable model quirks**: Replay requires as little as one past event, whereas Novel skill improves substantially as more past events fit in context (via more events, shorter event lengths, or longer contexts)—Claude-Opus-4.8 (High) more than doubles from 24% to 58%, and Chronos-2 rises from 6% to 35%. Exceptions include TiRex-2, which degrades with more events (falling 48.1 points on OpenDC Novel), and Gemini-3.1-Pro, which suffers sharp long-context degradation at $C_4$ (-13.5 points Replay, -17.2 points Novel).
- **A four-order-of-magnitude latency gap separates LLMs and TSFMs, and win rate splits from skill**: Frontier LLMs lead overall skill (72.5% vs. 64.5%) but take 270–355 seconds per series versus 0.04–0.42 seconds for most TSFMs. Under probabilistic wQL average win rate, quantile-producing TSFMs t0-gamma (66.2%) and Timestral (63.5%) outperform median-only Claude-Opus-4.8 (High) (63.2%).

## Highlights & Insights
- **Decoupling simulator dynamics from closed-form responses resolves the counterfactual evaluation dilemma**: Keeping domain simulators for realistic baseline trajectories while imposing exact closed-form relationships eliminates both missing counterfactuals and simulator instability/noise, ensuring benchmark errors reflect covariate understanding cleanly.
- **Shared-history Replay vs. Novel pairing acts as a sharp diagnostic probe**: Holding the entire history fixed and varying only whether future covariates lie inside or outside the observed range exposes models like TS-ICL and XGBoost that appear strong on Replay yet fail to extrapolate.
- **Anonymized text prompting confirms genuine reasoning gains in frontier LLMs**: Even when variable names are stripped to dummy IDs (`<covariate_1>`) and outputs are restricted to median point forecasts, reasoning LLMs achieve the highest overall skill—with High vs. Medium reasoning effort lifting Gemini-3.1-Pro by 11.8 points—highlighting strong symbolic/numerical extrapolation on single-covariate tasks while revealing limits under 5-covariate joint extrapolation.
- **Reusable testbed for world-model training and natural-language what-if agents**: Beyond evaluation, simulator-backed intervention environments can serve as synthetic training corpora for in-context causal forecasters and as a foundation for LLM agents that translate free-form natural-language what-if queries into explicit covariate trajectories.

## Limitations & Future Work
- **Idealized single-regime dynamics and clean covariate sets**: As noted in Appendix E, every task remains within a single regime without saturation limits, regime shifts, or overlapping interventions, and every provided covariate genuinely affects the target—leaving irrelevant, confounded, or misleading covariates for future extensions.
- **Hand-crafted closed-form magnitudes and sim-to-real gap**: Secondary covariate weights and several constants are manually chosen for clean separability rather than derived from full simulator physics, so the benchmark tests in-context numerical extrapolation rather than domain physics fidelity; validating these findings under real-world irreducible noise remains open.
- **Asymmetric evaluation setup between LLMs and TSFMs**: TSFMs run locally on an A100 GPU emitting nine quantiles, whereas LLMs run via cloud APIs emitting only median point forecasts (penalizing their probabilistic wQL and mixing network latency into inference time). Efficient quantile elicitation from LLMs and hybrid LLM+TSFM architectures remain promising directions.

## Related Work & Insights
- **vs fev-bench (Shchur et al., 2025)**: fev-bench provides realistic zero-shot forecasting evaluation with real-world covariates (46 covariate tasks), but is restricted to covariate ranges observed in the datasets and aggregate scoring; WhatIf-Bench complements it by testing out-of-range what-if extrapolation and single-axis failure diagnosis.
- **vs Berthelier et al. (2026)**: That study probes Chronos-2 and TabPFN-TS on a small set of toy covariate-target functions (identity, sum, aggregate, quadratic); WhatIf-Bench scales this paradigm to four mechanistic domains, 100 target series, 37,665 tasks, and 14 model configurations, systematically quantifying the Replay–Novel gap.
- **vs DoTime (Thumm et al., 2026) / CRN (Bica et al., 2020)**: Causal time series treatment-effect benchmarks and models typically train per system or use purely synthetic structural causal models; WhatIf-Bench targets zero-shot in-context forecasters that must infer covariate mechanisms solely from limited historical context.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Brings causal semi-synthetic evaluation to zero-shot covariate forecasting with a clean paired Replay/Novel extrapolation design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 14 LLM, TSFM, and regression configurations across 37,665 tasks with thorough simulator breakdowns, alternative references, tuned baselines, and win-rate analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, disciplined experimental framing, and complete disclosure of all closed-form relationships and protocols in the appendices.
- Value: ⭐⭐⭐⭐⭐ Pinpoints out-of-range multi-covariate extrapolation as the central open bottleneck for intervention-aware foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting](muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti.md)
- [\[ICLR 2027\] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode.md)
- [\[ICLR 2026\] TimeRecipe: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness](../../ICLR2026/time_series/timerecipe_a_time-series_forecasting_recipe_via_benchmarking_module_level_effect.md)
- [\[ICLR 2027\] Deep Time-series Forecasting Needs Kernelized Moment Balancing](deep_time-series_forecasting_needs_kernelized_moment_balancing.md)
- [\[ICLR 2027\] CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting](ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore.md)

</div>

<!-- RELATED:END -->
