---
title: >-
  [Paper Note] SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference
description: >-
  [NeurIPS 2026][Others][survival analysis] To address the difficulty of modeling right-censored data and heavy reliance on hyperparameter tuning and parametric assumptions, this paper presents SurvivalPFN, the first prior-data fitted network (PFN) foundation model for survival analysis, amortizing Bayesian inference via large-scale pretraining on identifiable synthetic DGPs to output calibrated survival distributions in a single forward pass.
tags:
  - "NeurIPS 2026"
  - "Others"
  - "survival analysis"
  - "foundation model"
  - "in-context learning"
  - "Bayesian inference"
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/others/survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/others/survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference/) for clean math rendering, diagrams, and cross-venue search.

# SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15488](https://arxiv.org/abs/2605.15488)  
**OpenReview**: [https://openreview.net/forum?id=bJ348fNOVg](https://openreview.net/forum?id=bJ348fNOVg)  
**Code**: [https://github.com/rgklab/SurvivalPFN](https://github.com/rgklab/SurvivalPFN)  
**Area**: Others  
**Keywords**: survival analysis, prior-data fitted networks, in-context learning, Bayesian inference, tabular foundation models  
**Web**: [https://en.papernotes.org/NeurIPS2026/others/survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference/](https://en.papernotes.org/NeurIPS2026/others/survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference/)  

## TL;DR
Addressing the core challenge of modeling right-censored time-to-event outcomes without specialized architectures and tedious hyperparameter tuning, this paper introduces SurvivalPFN, an in-context Bayesian foundation model pretrained on synthetic identifiable data-generating processes that produces calibrated individual survival distributions in a single forward pass.

## Background & Motivation
Survival analysis is the foundational statistical framework for modeling time-to-event outcomes across medicine, ICU monitoring, reliability engineering, customer churn prediction, and financial credit scoring. A distinctive trait of survival data is right-censoring, where the event is not observed within the finite follow-up window, and analysts only know that the true event time exceeds the recorded censoring duration. Classical survival techniques, epitomized by the Cox proportional hazards (CoxPH) model, impose rigid parametric or semi-parametric constraints such as constant hazard ratios and linear covariate dependencies. Subsequent tree-based ensembles (e.g., Random Survival Forests) and deep neural survival models (e.g., DeepSurv, DeepHit, MTLR, and continuous-time mixture models like DSM and SuMoNet) deliver enhanced modeling flexibility. However, these methods inevitably demand extensive hyperparameter tuning, remain vulnerable to severe overfitting in small-cohort regimes, and frequently rely on pre-specified discrete time grids or restrictive parametric families.

From an uncertainty-quantification standpoint, Bayesian survival modeling provides a principled path by placing priors over parameters and integrating across the posterior predictive distribution. Yet in flexible nonlinear formulations, likelihood evaluations often require intractable numerical integrals, while the posterior normalizing constant is analytically unreachable. Standard approximate inference schemes such as Markov chain Monte Carlo (MCMC) and variational inference (VI) require thousands of optimization steps per dataset, incurring prohibitive computational costs and impeding real-time clinical workflows. Furthermore, Tsiatis' non-identifiability theorem establishes that observed time-to-event tuples alone cannot identify the joint distribution of event and censoring times without structural assumptions; generating synthetic priors with dependent censoring guarantees inconsistency regardless of model capacity.

Addressing the tension between model flexibility, inference speed, and the requirement for substantial methodological expertise on every new dataset, this paper amortizes Bayesian posterior inference through large-scale offline pretraining. Inspired by prior-data fitted networks (PFNs) that enable transformers to approximate posterior predictive distributions in-context, the computation is shifted to an offline simulation stage over synthetic, identifiable data-generating processes (DGPs). **Core idea: formulate right-censored survival prediction as in-context Bayesian posterior inference, pretrain a transformer foundation model (SurvivalPFN) on millions of synthetic DGPs satisfying conditional independent censoring, and infer calibrated posterior predictive survival curves in a single forward pass on any unseen real-world dataset.**

## Method

### Overall Architecture
SurvivalPFN amortizes dataset-specific Bayesian posterior calculations into an offline synthetic pretraining phase. During inference, the model takes an observed right-censored dataset $\mathcal{D} = \{(x_i, t_i, \delta_i)\}_{i=1}^N$ as context (where $x_i \in \mathbb{R}^d$ are covariates, $t_i = \min(e_i, c_i)$ is observed time, and $\delta_i = \mathbb{I}[e_i \le c_i]$ is the event indicator) along with query covariates $x^*$. By supplying an explicit query control indicator $\widetilde{\delta}^* = 1$ requesting the event-time distribution, the model maps context and query tokens through an asymmetric-attention transformer encoder to logits over $L = 1024$ time bins, producing the individual posterior predictive survival distribution (PPSD) $\widehat{S}(t \mid x^*, \mathcal{D})$ via cumulative tail summation and monotone transformation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Right-censored context dataset<br/>D = {(x_i, t_i, δ_i)} and query x*"] --> B["Context-adaptive monotone transformation<br/>lognormal2normal coordinate mapping"]
    B --> C["Asymmetric-attention transformer encoder<br/>context all-to-all + query-to-context cross-attention"]
    C --> D["Target-controlled predictive head<br/>query indicator δ~*=1 specifies event PPD"]
    D --> E["Discretized L=1024 bin softmax<br/>cumulative probability tail summation"]
    E --> F["Calibrated individual survival curve<br/>S_hat(t|x*, D) generated in single forward pass"]
```

### Key Designs

**1. Identifiable synthetic prior family and DGP simulation: enforcing consistency and preventing non-identifiability**

Tsiatis' non-identifiability theorem proves that without independence assumptions, the marginal survival function $S_{E \mid X}$ cannot be uniquely determined from observed data $(X, T, \Delta)$ alone. To guarantee asymptotic consistency of the amortized target, SurvivalPFN generates pretraining tasks strictly under conditional independent censoring ($E \perp C \mid X$) and positivity. The simulator initializes a random multilayer perceptron (MLP) with additive Gaussian noise to construct rich, correlated covariate spaces $X$. Conditioned on $X$, two independent MLP blocks generate latent event times $E$ and censoring times $C$, shifted to enforce non-negativity. To encompass diverse empirical survival regimes, the framework mixes four prior families: naive priors (raw MLP outputs), survival-distribution priors (smooth random Bernstein monotone maps pushing uniform noise to flexible densities), mixture priors (covariate-dependent Weibull and log-normal mixtures), and kitchen-sink meta-priors. The simulator incorporates four censoring regimes: uniform, random tabular, administrative (staggered entry with fixed study end), and conditional independent censoring. Proposition 3.1 and C.1 formally prove that under an identifiable survival prior, the Bayesian posterior predictive survival distribution converges almost surely to the true conditional survival function as $N \to \infty$:
$$S_{E \mid X, \mathcal{D}}(t \mid x^*, \mathcal{D}) = \int_{\Theta} S_{E \mid X, \Theta}(t \mid x^*, \theta) f_{\Theta \mid \mathcal{D}}(\theta \mid \mathcal{D}) d\theta \xrightarrow[N \to \infty]{\text{a.s.}} S_{E \mid X, \Theta}(t \mid x^*, \theta^*)$$
SurvivalPFN inherits this asymptotic consistency in the exact amortization limit.

**2. Target-controlled query indicator and asymmetric attention: decoupling event/censoring predictive targets**

To equip a single foundation model with the dual capacity to reason over censoring mechanisms and selectively isolate event distributions, SurvivalPFN provides a binary query indicator $\widetilde{\delta}^* \in \{0, 1\}$. Supplying $\widetilde{\delta}^* = 1$ prompts the network to emit the event-time PPD (whose tail sum yields the PPSD), whereas $\widetilde{\delta}^* = 0$ queries the posterior predictive censoring distribution (PPCD). During pretraining, the model alternates between three query schedules: event-only, both (duplicating queries to predict both targets simultaneously), and random sampling based on context censoring prevalence. Structurally, the architecture employs a 20-layer transformer encoder (384 hidden dimension, RMS query-key normalization, parallel SwiGLU feed-forward layers, ~20M parameters) devoid of positional encodings. An asymmetric attention mask allows context tokens to interact bidirectionally, while query tokens attend strictly to context tokens and not to each other. This setup guarantees strict permutation invariance over context samples and enables parallel, conditionally independent multi-query batch inference.

**3. Context-adaptive monotone time transformation and histogram binning: normalizing heterogeneous time scales**

Empirical survival durations span vastly different orders of magnitude (from hours to decades) and feature heavy right-skewed tails. Directly binning raw time causes severe resolution collapse and fails across diverse cohorts. SurvivalPFN applies a context-adaptive monotone transformation $g_{\mathcal{D}}(\cdot)$ to observed times before discretization. The default `lognormal2normal` transform maps positive time $t > 0$ to standardized coordinates:
$$g_{\mathrm{LN}}(t) = \frac{\log t - \mu}{\sigma}, \quad \sigma^2 = \log\left(1 + \frac{s^2}{m^2}\right), \quad \mu = \log(m) - \frac{1}{2}\sigma^2$$
where $m$ and $s^2$ are context sample mean and variance. This formulation preserves temporal ranking, smoothens heavy tails, and supports smooth tail extrapolation beyond the maximum observed context duration. The model allocates $L = 1024$ fixed-width bins in transformed space, emitting probability mass vector $q_\omega$ via softmax. Pointwise survival probabilities are obtained by summing tail probabilities above the transformed query threshold:
$$\widehat{S}_\omega(t \mid x^*, \mathcal{D}) = \sum_{\ell: g_{\mathcal{D}}^{-1}(\mathcal{I}_\ell) > t} q_{\omega, \ell}(x^*, \widetilde{\delta}^* = 1, \mathcal{D})$$

### Loss & Training
SurvivalPFN utilizes simulator-provided latent targets during offline training: $r_\theta^*(\widetilde{\delta}^*) = \widetilde{\delta}^* e_\theta^* + (1 - \widetilde{\delta}^*) c_\theta^*$. Letting $\kappa_{\mathcal{D}^{tr}}(r) \in \{1, \ldots, L\}$ denote the transformed-time bin index containing $g_{\mathcal{D}^{tr}}(r)$, the network is optimized via discrete negative log-likelihood (NLL):
$$\mathcal{L}_{\mathrm{NLL}}(\omega) = \mathbb{E}_{\theta \sim \pi(\cdot)} \mathbb{E}_{\mathcal{D}^{tr}, x^*, e^*, c^*, \widetilde{\delta}^*} \left[ -\log q_{\omega, \kappa_{\mathcal{D}^{tr}}(r^*(\widetilde{\delta}^*))}(x^*, \widetilde{\delta}^*, \mathcal{D}^{tr}) \right]$$
At the population optimum, this tractable objective recovers the conditional Bayes-optimal posterior predictive distribution.

Training is executed across two distinct phases:
1. **Predictive Pretraining Phase**: Initialized on general tabular synthetic tasks following TabDPT, trained on 4 NVIDIA A100 GPUs for 1 week with 16,384 maximum context length, optimized by AdamW with warmup and cosine annealing;
2. **Survival Specialization Phase**: Fine-tuned on identifiable right-censored survival DGPs with discrete NLL loss on 1 NVIDIA H100 GPU for 2.5 days with 2,048 maximum context length, employing the schedule-free optimizer.

## Key Experimental Results

### Main Results
The authors evaluate SurvivalPFN on an extensive benchmark of 81 real-world survival datasets, holding out 61 datasets for final evaluation (20 datasets used solely for validation checkpoint selection). The study compares 21 models across 5 methodological families over 10 repeated 70%/30% train/test splits across 5 evaluation metrics: Integrated Brier Score (IBS), Concordance Index (CI), D-calibration chi-square, Mean Absolute Error via pseudo-observations (MAE-PO), and Log-Rank reliability.

The table below summarizes median ranks across all 61 benchmark datasets (lower rank indicates better performance, reported with 95% bootstrap confidence intervals) alongside runtime characteristics:

| Model Family | Model Name | Overall Rank | IBS Rank | CI Rank | D-calib Rank | MAE Rank | Runtime / Robustness |
|---|---|---|---|---|---|---|---|
| **Tabular Foundation Model (Ours)** | **SurvivalPFN (Ours)** | **3.8 [3.2, 4.4]** | **4.0 [3.0, 5.0]** | 6.0 [5.0, 7.5] | 6.0 [4.5, 8.0] | **4.0 [3.0, 5.5]** | **Seconds per dataset (approaching CoxNet)** |
| Tabular Foundation Model Reduction | StaticSurvivalTFM (TabDPT) | 12.0 [11.0, 13.5] | 13.0 [11.5, 14.5] | 13.0 [11.0, 14.5] | 15.0 [13.0, 16.5] | 10.0 [8.5, 12.0] | High context expansion overhead |
| Classical Statistical Model | CoxPH | 14.0 [12.5, 15.0] | 14.0 [12.0, 16.0] | 12.0 [10.0, 14.0] | 14.0 [12.0, 16.0] | 13.0 [11.0, 15.0] | Fast but failed on 13 datasets (singular Hessian) |
| Classical Statistical Model | CoxNet (Elastic-net) | 8.5 [7.5, 10.0] | 8.0 [6.5, 10.0] | 9.0 [7.5, 11.0] | 11.0 [8.5, 13.0] | 8.0 [6.5, 10.0] | Fastest baseline, limited non-linear capacity |
| Tree-based Ensemble | Random Survival Forests (RSF) | 5.5 [4.5, 7.0] | 6.0 [4.5, 7.5] | **3.5 [2.5, 5.0]** | 8.0 [6.0, 10.0] | 7.0 [5.5, 8.5] | Moderate runtime, very strong CI ranking |
| Tree-based Ensemble | CWGB (Component-wise Boosting) | 6.5 [5.0, 8.0] | 7.0 [5.5, 8.5] | 4.0 [3.0, 6.0] | 9.0 [7.0, 11.5] | 7.5 [6.0, 9.5] | Higher training time, sensitive to sample size |
| Discrete-time Neural Model | DeepSurv | 7.0 [5.5, 8.5] | 8.0 [6.0, 9.5] | 5.0 [3.5, 7.0] | 10.0 [7.5, 12.0] | 8.0 [6.0, 10.0] | Demands tuning, degenerated on 1 dataset |
| Discrete-time Neural Model | DeepHit | 9.0 [7.5, 10.5] | 9.5 [8.0, 11.5] | 5.5 [4.0, 7.5] | 12.0 [9.5, 14.0] | 10.0 [8.0, 12.0] | Strong discrimination, weaker calibration |
| Discrete-time Neural Model | MTLR | 7.5 [6.0, 9.0] | 7.0 [5.0, 8.5] | 8.0 [6.5, 10.0] | 7.5 [5.5, 10.0] | 8.0 [6.5, 10.0] | Balanced performance, grid-dependent |
| Discrete-time Neural Model | IWSG | 13.0 [11.0, 14.5] | 12.0 [10.0, 14.0] | 11.0 [9.0, 13.5] | 13.0 [10.5, 15.0] | 12.0 [10.0, 14.0] | Extremely slow, timed out on 5 datasets |
| Continuous-time Neural Model | DSM (Weibull Mixture) | 10.0 [8.0, 11.5] | 10.0 [8.0, 12.0] | 10.0 [8.0, 12.0] | 9.0 [7.0, 11.5] | 11.0 [9.0, 13.0] | Difficult optimization, NaNs on 2 datasets |
| Continuous-time Neural Model | SuMoNet (Monotonic NN) | 11.0 [9.5, 12.5] | 11.0 [9.0, 13.0] | 12.0 [10.0, 14.0] | 8.5 [6.5, 11.0] | 11.0 [9.5, 13.0] | Computationally heavy automatic differentiation |
| Continuous-time Neural Model | SurvivalMDN | 9.5 [8.0, 11.0] | 9.0 [7.0, 11.0] | 9.5 [7.5, 12.0] | 8.0 [6.0, 10.5] | 10.0 [8.0, 12.0] | Large memory footprint, OOM on hdfail |

### Ablation Study
The ablation suite investigates variations across predictive pretraining initialization, synthetic prior families, monotone time transformations, training losses, query schedules, and variable train/query ratios:

| Variant | Predictive Pretrain | Prior Family | Time Transform | Loss Function | Query Schedule | Overall Median Rank | Key Takeaway |
|---|---|---|---|---|---|---|---|
| **v01 (Default)** | **✓** | **Surv.-dist.** | **lognormal2normal** | **NLL** | **Both** | **3.2** | **Best overall configuration; top IBS and D-calibration** |
| v02 | ✓ | Surv.-dist. | time2quantile | NLL | Both | 5.8 | Quantile mapping cannot extrapolate tail times, causing significant rank degradation |
| v04 | ✓ | Surv.-dist. | time2quantile | CE (smoothed) | Random | 6.4 | Smoothed CE on quantile bins blurs distribution tail accuracy |
| v06 | ✓ | Surv.-dist. | lognormal2normal | NLL | Random | 4.1 | Random indicator scheduling slightly degrades dual-task optimization |
| v08 | ✓ | Kitchen-sink | lognormal2normal | NLL | Event-only | 4.3 | Meta-prior introduces extra variance compared to smooth Bernstein prior |
| v10 | ✓ | Surv.-dist. | lognormal2normal | NLL | Event-only | 3.9 | Event-only supervision performs reliably but lacks PPCD synergy |
| v12 | ✓ | Naive (MLP) | lognormal2normal | NLL | Event-only | 5.2 | Generic tabular outputs lack realistic survival shapes, harming calibration |
| v13 | ✗ | Naive (MLP) | lognormal2normal | CE (smoothed) | Random | 7.9 | Lack of predictive pretraining severely impairs tabular in-context adaptation |

### Key Findings
1. **Unmatched superiority on small cohorts**: On the 24 small datasets ($N < 500$), SurvivalPFN dramatically outperforms all 20 baselines across all 5 evaluation metrics. Deep networks suffer severe overfitting in this regime, whereas SurvivalPFN exploits diverse synthetic prior knowledge to generalize immediately.
2. **Robustness across censoring rates**: Across low ($<33\%$), medium ($33\%-67\%$), and high ($\ge 67\%$) censoring strata, SurvivalPFN consistently ranks in the top tier, demonstrating that synthetic pretraining under conditional independence imparts strong resilience against heavy censoring distortions.
3. **Exceptional operational efficiency and stability**: While baseline models suffered 28 failure runs (CoxPH encountered 13 singular Hessian failures; IWSG timed out on 5 cohorts; DSM and SurvivalMDN triggered NaNs or OOMs), SurvivalPFN executed successfully on 100% of benchmark runs, delivering inference speeds matching regularized CoxNet.
4. **Dominance over generic tabular foundation models**: Directly applying generic tabular foundation models (TabPFN, TabICL, MITRA) to uncensored subsets yields significantly worse IBS and calibration, highlighting that pretraining on identifiable, censoring-aware survival tasks is indispensable for trustworthy time-to-event inference.

## Highlights & Insights
- **Amortizing intractable Bayesian survival inference**: By framing survival prediction as meta-learning over identifiable simulators, SurvivalPFN eliminates the need for per-dataset MCMC iterations or variational updates, enabling instant posterior predictive distributions in a single forward pass.
- **Identifiability-aware synthetic prior design**: Rather than treating tabular foundation models as generic black boxes, the authors operationalize Tsiatis' theorem by constructing simulators strictly satisfying $E \perp C \mid X$, establishing asymptotic consistency for the in-context survival target.
- **Target query indicator $\widetilde{\delta}^*$ for process decoupling**: The addition of a lightweight binary control flag allows the transformer to internalize the joint dynamics of both the event and censoring processes, creating an elegant architectural foundation extendable to competing risks and causal counterfactual survival prediction.

## Limitations & Future Work
- **Strict dependence on conditional independent censoring**: If real-world data exhibit informative dependent censoring ($E \not\perp C \mid X$, e.g., patients dropping out specifically due to acute, unmeasured symptom deterioration), non-parametric identifiability collapses, and SurvivalPFN cannot disentangle true risk from censoring bias. Incorporating identifiable dependent-censoring copulas into synthetic priors remains an open avenue.
- **Sub-linear scaling on massive cohorts**: On massive datasets ($N \ge 5000$), SurvivalPFN's performance advantage narrows relative to fully tuned deep neural networks due to the 2,048 token context limitation and lossy in-context attention aggregation over large tables. Developing hierarchical retrieval-augmented PFNs or linear-attention variants is an important future research direction.

## Related Work & Insights
- **vs. StaticSurvivalTFM (Kim et al., 2026)**: StaticSurvivalTFM reduces survival modeling to time-indexed binary classification tasks using frozen general TFMs, which expands context token counts by a factor of $K$ and triggers severe context memory bottlenecks; SurvivalPFN natively pretrains on continuous-time survival processes, operating with high context efficiency.
- **vs. SIC (Seletkov et al., 2026)**: Concurrent SIC model relies strictly on parametric extended-hazard formulations and unconditional random censoring ($E \perp C$); in contrast, SurvivalPFN supports covariate-dependent conditional independent censoring ($E \perp C \mid X$), integrates non-parametric Bernstein priors, and establishes formal asymptotic consistency guarantees.
- **vs. Classical & Deep Survival Baselines (DeepSurv / RSF / MTLR / DSM)**: Traditional baselines demand extensive per-dataset hyperparameter tuning and frequently collapse on small or heavily censored data; SurvivalPFN provides instantaneous, zero-shot, calibrated predictions without task-specific optimization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of prior-data fitted networks to survival analysis with identifiable prior modeling and single-pass Bayesian amortization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 81 real-world datasets, 21 competitive baselines, 5 core metrics, and granular sample-size and censoring strata.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, lucid narrative flow, transparent ablation studies, and comprehensive appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers an out-of-the-box, highly calibrated survival foundation model for high-stakes decision-making in biomedicine, engineering, and finance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Neural Galerkin Normalizing Flows for Bayesian Inference of Diffusions with Inaccessible Boundaries](https://en.papernotes.org/NeurIPS2026/others/neural_galerkin_normalizing_flows_for_bayesian_inference_of_diffusions_with_inac/)
- [\[NeurIPS 2026\] To discretize continually: Mean shift interacting particle systems for Bayesian inference](https://en.papernotes.org/NeurIPS2026/optimization/to_discretize_continually_mean_shift_interacting_particle_systems_for_bayesian_i/)
- [\[NeurIPS 2026\] Learning Survival Models with Right-Censored Reporting Delays](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_survival_models_with_right-censored_reporting_delays/)
- [\[NeurIPS 2026\] RT-J: Large-Scale Pretraining of Relational Transformers for Context-Efficient Predictions](https://en.papernotes.org/NeurIPS2026/graph_learning/rt_j_large_scale_pretraining_of_relational_transformers_for_context_eff/)
- [\[NeurIPS 2026\] Context-weighted Discrete Flow Matching](https://en.papernotes.org/NeurIPS2026/generative_models/context_weighted_discrete_flow_matching/)

</div>

<!-- RELATED:END -->
