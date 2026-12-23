---
title: >-
  [Paper Note] Celeus: Certifiable and Efficient LLM Evaluation via e-Processes
description: >-
  [NeurIPS 2026][LLM Evaluation][e-Processes] Proposes an anytime-valid confidence sequence framework using e-processes, active uncertainty-guided sampling, and lightweight surrogate scoring to certify LLM evaluation with 54%-62% fewer samples.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - e-Processes
  - Active Testing
  - Surrogate Estimation
date: 2026-10-29
content_hash: 4e583ad3ac019b1a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/celeus_certifiable_and_efficient_llm_evaluation_via_e_processes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/celeus_certifiable_and_efficient_llm_evaluation_via_e_processes/) for clean math rendering, diagrams, and cross-venue search.

# Celeus: Certifiable and Efficient LLM Evaluation via e-Processes

**Conference**: NeurIPS 2026  
**arXiv**: [2606.20820](https://arxiv.org/abs/2606.20820)  
**Code**: [https://github.com/zyecs/celeus](https://github.com/zyecs/celeus)  
**Area**: LLM Evaluation  
**Keywords**: LLM Evaluation, e-Processes, Anytime-Valid Confidence Sequences, Active Testing, Surrogate-Assisted Estimation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/celeus_certifiable_and_efficient_llm_evaluation_via_e_processes/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/celeus_certifiable_and_efficient_llm_evaluation_via_e_processes/)  

## TL;DR
Addressing the issue where sequential testing and adaptive early stopping violate nominal coverage guarantees (double dipping), Celeus introduces an anytime-valid confidence sequence framework based on e-processes combined with active uncertainty-guided sampling and lightweight surrogate scoring, preserving nominal coverage while reducing evaluated samples by 54%–62%.

## Background & Motivation
As large language models (LLMs) are widely deployed across multi-turn dialogue, code generation, and complex logical reasoning, rigorous and systematic assessment of their true capabilities has become a critical prerequisite for deployment decisions. Current benchmark practices predominantly concentrate on scaling up dataset sizes or expanding task diversity, yet remain fundamentally weak in the statistical reliability of the evaluation protocol itself. Evaluators typically report empirical mean scores across a chosen set of test items without formal confidence bounds reflecting distance to true population performance, lacking statistically principled stopping rules that prevent either premature decisions or wasteful, expensive scoring when estimates have already converged.

Certifiable evaluation tackles this challenge by sequentially curating evaluation samples and updating confidence intervals (CIs) that cover true performance with high probability (e.g., 95%), stopping when the CI width reaches a target precision $\epsilon$. However, classical statistical confidence intervals rely on fixed-sample static assumptions; repeatedly querying whether to stop based on dynamically updating CIs incurs severe multi-testing bias that invalidates nominal coverage. Even recent sequential frameworks like Cer-Eval derive their theoretical certificates from static data partition assumptions while in practice iteratively learning and refining partitions from observed data. This "double dipping" — using the same data to construct partitions and quantify within-cluster uncertainty — violates adaptive concentration inequalities, causing empirical miscoverage under a nominal 95% confidence level to surge to 16.1%.

Furthermore, directly applying classical martingale tools to construct anytime-valid confidence sequences often yields overly conservative, slow-shrinking intervals that remain prohibitively expensive for open-ended text generation or human-preference benchmarks. **The core idea of this paper is to bridge this gap by uniting e-process hypothesis test inversion with non-uniform active sampling and off-the-shelf lightweight surrogate scoring, constructing single-step inferential signals that remain strictly conditionally unbiased given the past and prioritizing high-residual instances via variance-optimal principles to achieve near-parametric shrinkage rates with guaranteed anytime validity.**

## Method

### Overall Architecture
Given a finite pool $\mathcal{D}_N$ of $N$ candidate evaluation items, Celeus seeks to certify the target model $f$'s true population risk $R$ with $(1-\alpha)$ anytime-valid coverage while minimizing expensive true evaluations or human scoring. The sequential pipeline proceeds across four tightly coordinated components: at each round $t$, the system uses an unfine-tuned lightweight surrogate model to assign low-cost risk predictions across unevaluated pool items, establishing a surrogate-completed baseline; an uncertainty-guided active sampling policy then computes selection probabilities to draw the most informative sample and query its true target risk; next, the observed surrogate residual is injected into the baseline via inverse-probability weighting (IPW), generating a single-step inferential signal $\hat{S}_t$ that is strictly conditionally unbiased for the finite-pool risk $R_N$; finally, parallel e-tests over a candidate grid invert a hedged capital process into an empirical finite-pool CI, combine it with a Hoeffding population generalization bound, monitor whether the total CI width satisfies $\le \epsilon$ to trigger adaptive stopping, and output a LURE-weighted asymptotically unbiased point estimate.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Finite Evaluation Pool & Lightweight Surrogate Model"] --> B["Conditionally Unbiased Inferential Signal<br/>Surrogate Baseline + IPW Residual Correction"]
    B --> C["Uncertainty-Guided Active Sampling<br/>Approximating Variance-Optimal Proposal"]
    C --> D["Anytime-Valid CI via e-Process Inversion<br/>Hedged Capital Process + Population Correction"]
    D -->|Interval Width ≤ ε Triggers Stopping| E["Sequential Unbiased Performance Estimator<br/>LURE Non-Uniform Weighted Point Estimate"]
```

### Key Designs

**1. Conditionally Unbiased Inferential Signal: Surrogate Baseline and Inverse-Probability-Weighted Residual Correction**

In sequential pool-based evaluation, naively incorporating surrogate predictions under active, non-uniform selection introduces substantial selection bias. Celeus resolves this by coupling a control-variate surrogate baseline with an inverse-probability-weighted residual update. At round $t$, let $i_{1:t-1}$ denote previously evaluated indices and $\mathcal{J}_{t-1} = [N] \setminus i_{1:t-1}$ the remaining unevaluated subset. The evaluator establishes a baseline estimate using observed true risks for evaluated samples and surrogate risk predictions $\tilde{\ell}_f(\bm{x})$ for unevaluated samples; upon selecting index $i_t$ via conditional proposal distribution $q_t(i_t \mid i_{1:t-1}, \mathcal{D}_N)$ and observing its true risk $\ell(f(\bm{x}_{i_t}), y_{i_t})$, it incorporates an IPW-scaled residual:
$$
\hat{S}_t = \frac{\sum_{m=1}^{t-1}\ell(f(\bm{x}_{i_m}), y_{i_m}) + \sum_{j\in\mathcal{J}_{t-1}}\tilde{\ell}_f(\bm{x}_j)}{N} + \frac{\ell(f(\bm{x}_{i_t}), y_{i_t}) - \tilde{\ell}_f(\bm{x}_{i_t})}{N q_t(i_t \mid i_{1:t-1}, \mathcal{D}_N)}.
$$
Crucially, this signal satisfies conditional unbiasedness: regardless of past sampling trajectory and adaptive proposal shifts, as long as $q_t > 0$, $\mathbb{E}[\hat{S}_t \mid \mathcal{F}_{t-1}] = R_N$ holds exactly. This strips away any selection drift, providing an immaculate foundation for constructing downstream supermartingales and e-processes.

**2. Uncertainty-Guided Active Sampling: Approximating the Variance-Optimal Proposal**

The contraction speed of the e-process confidence sequence depends directly on the cumulative conditional variance of $\hat{S}_t$. Analysis reveals that the only term in $\mathrm{Var}[\hat{S}_t \mid \mathcal{F}_{t-1}]$ governed by $q_t$ is the sum of squared residuals divided by $q_t$. By Cauchy-Schwarz, the oracle variance-minimizing proposal is $q_t^*(j) \propto |\ell(f(\bm{x}_j), y_j) - \tilde{\ell}_f(\bm{x}_j)|$. Because true labels are unavailable prior to evaluation, Celeus formulates label-free proxy strategies: for 0-1 classification loss, it leverages the target model's predictive dispersion $\ell_{\mathrm{disp}}(f, \bm{x}) = 1 - \sum_y p_f^2(y \mid \bm{x})$ as a surrogate score, alongside a hard pseudo-loss $\ell_{\mathrm{hard}}(f, g, \bm{x}) = \mathbb{I}\{\hat{y}_f(\bm{x}) \neq \hat{y}_g(\bm{x})\}$ against a frozen lightweight surrogate model $g$ (e.g., open-source 7B/8B models). The discrepancy $|\ell_{\mathrm{hard}} - \ell_{\mathrm{disp}}|$, combined with a probability floor parameter $\beta$ enforcing $q_{\min} > 0$, actively prioritizes instances where the target and surrogate models disagree and target predictions exhibit high entropy, empirically recovering over 50%–67% of the oracle variance reduction.

**3. Anytime-Valid Confidence Sequences via e-Process Test Inversion**

To transform conditionally unbiased signals into valid stopping intervals, Celeus splits the total error budget into $\alpha_1 + \alpha_2 = \alpha$ (evenly divided). For each candidate value $\upsilon \in [L, U]$ of the finite-pool risk $R_N$, it formulates the null hypothesis $\mathcal{H}_0(\upsilon): R_N = \upsilon$. Signals are scaled to $[0, 1]$ via predictable bounds $[a_t, b_t]$ as $\bar{S}_t$ and $\bar{\upsilon}_t$, ensuring $\bar{S}_t - \bar{\upsilon}_t$ is a zero-mean martingale difference under $\mathcal{H}_0(\upsilon)$. Celeus then deploys a hedged capital process:
$$
\mathcal{K}_t^\pm(\upsilon) = \theta \prod_{i=1}^t \left(1 + \lambda_i^+(\upsilon)(\bar{S}_i - \bar{\upsilon}_i)\right) + (1-\theta) \prod_{i=1}^t \left(1 - \lambda_i^-(\upsilon)(\bar{S}_i - \bar{\upsilon}_i)\right),
$$
where predictable betting fractions $\lambda_i^\pm(\upsilon)$ adapt to running sample variance within admissible boundaries. By Ville's inequality, false rejection of the true null across all stopping times is bounded by $\alpha_1$. Inverting this test across candidate values yields the finite-pool interval $\mathcal{M}_t^\pm = \bigcap_{i \le t} \{\upsilon: \mathcal{K}_i^\pm(\upsilon) < 1/\alpha_1\}$. An external Hoeffding generalization correction $\Delta_N(\alpha_2) = (U-L)\sqrt{\frac{\log(2/\alpha_2)}{2N}}$, which depends strictly on the total pool size $N$, lifts the interval to the population risk via Minkowski sum: $C_t = (\mathcal{M}_t^\pm \oplus [-\Delta_N, \Delta_N]) \cap [L, U]$. The sequence satisfies $\mathbb{P}(\exists t: R \notin C_t) \le \alpha$ for any stopping time, with width contracting at $\mathcal{O}(\log\log t \sqrt{\frac{\log t}{t}}) + \mathcal{O}(\frac{1}{\sqrt{N}})$.

**4. Sequential Unbiased Performance Estimator: LURE-Weighted Residual Aggregation**

Upon reaching the target precision threshold, reporting an empirical sample mean would suffer from persistent selection bias due to active sampling. Celeus incorporates the Levelled Unbiased Risk Estimator (LURE) formulation to aggregate historical residuals into a globally unbiased point estimate:
$$
\hat{R}_t = \frac{1}{N}\sum_{n=1}^N \tilde{\ell}_f(\bm{x}_n) + \frac{1}{t}\sum_{m=1}^t u_{m,t} \left(\ell(f(\bm{x}_{i_m}), y_{i_m}) - \tilde{\ell}_f(\bm{x}_{i_m})\right),
$$
where $u_{m,t} = 1 + \frac{N-t}{N-m}\left(\frac{1}{(N-m+1)q_m(i_m \mid i_{1:m-1}, \mathcal{D}_N)} - 1\right)$. This weighting term counterbalances the sequential, sampling-without-replacement non-uniformities. While unweighted sample averages exhibit persistent bias around $10^{-2}$, $\hat{R}_t$ remains tightly centered at zero throughout the sequential trajectory, ensuring $L^2$ consistency and exact finite-time unbiasedness.

## Key Experimental Results

### Main Results
Experiments are conducted on three standard NLP benchmarks: SST-2 binary sentiment classification ($N=68,221$), AG News multi-class topic classification ($N=127,600$), and MMLU multi-discipline knowledge QA ($N=115,700$). Target models comprise Llama-3-70B, DeepSeek-67B, Mixtral-8×7B, and Qwen-2.5-72B, paired with frozen 7B/8B surrogates (Llama-3-8B / Llama-2-7B). Stopping criteria target precision $\epsilon=0.05$ under significance level $\alpha=0.05$.

The table below reports empirical miscoverage rates at the stopping time when the CI reaches $\epsilon=0.05$ (nominal bound $\alpha = 0.05$):

| Method | Nominal Miscoverage Bound | Empirical Miscoverage (95% Wilson CI) | Anytime-Valid Certification |
|--------|---------------------------|---------------------------------------|------------------------------|
| Cer-Eval (Adaptive Partitioning SOTA) | 0.05 | 0.161 [0.158, 0.164] | ❌ Fails (Exceeds nominal bound >3×) |
| EValue (Uniform Sampling, No Surrogate) | 0.05 | 0.030 [0.029, 0.032] | ✅ Certified ($\le 0.05$) |
| Celeus (w/o Surr, Active Sampling Only) | 0.05 | 0.030 [0.029, 0.032] | ✅ Certified ($\le 0.05$) |
| **Celeus (Full Framework: Sampling + Surrogate)** | **0.05** | **0.021 [0.020, 0.023]** | **✅ Certified (Most Conservative & Robust)** |
| Oracle (Theoretical Variance-Optimal) | 0.05 | 0.028 [0.027, 0.030] | ✅ Certified (Theoretical Bound) |

### Ablation Study
The table below displays the median number of evaluated samples required to reach target precision $\epsilon=0.05$ across 6 surrogate-target pairs over 50 independent runs:

| Configuration / Method | SST-2 ($N=68,221$) | MMLU ($N=115,700$) | AG News ($N=127,600$) | Relative Sample Savings vs. EValue |
|------------------------|-------------------|-------------------|----------------------|-----------------------------------|
| EValue (Standard Uniform e-Process) | 6,889 | 8,144 | 15,336 | 0% (Baseline) |
| Celeus (w/o Surr, Active Sampling Only) | 3,844 | 5,110 | 8,298 | 37% – 46% savings |
| **Celeus (Full Model: Sampling + Surrogate)** | **3,156** | **3,242** | **5,840** | **54% – 62% savings** |
| Oracle (Infeasible Optimal Upper Bound) | 2,698 | 1,923 | 4,238 | 61% – 76% savings |

### Key Findings
- **Adaptive Partitioning Breaks Anytime Validity**: Cer-Eval re-estimates cluster assignments dynamically using historical evaluation points, violating static partition assumptions; this induces severe double dipping, causing empirical miscoverage to hit 16.1% compared to the nominal 5.0% threshold. Celeus strictly preserves validity at 2.1%.
- **Massive Efficiency Savings**: Celeus attains $\pm 0.025$ precision by auditing merely 2.8% (MMLU) to 4.6% (SST-2/AG News) of candidate pools, cutting evaluation sample requirements by 54%–62% compared to standard e-process baselines.
- **Unfine-tuned Small Models Provide High-Leverage Variance Reduction**: Compared to the active-only ablation (Celeus w/o Surr), adding an unfine-tuned 7B/8B proxy model yields an additional 10%–23% sample reduction when evaluating 70B-scale targets, closing 84%–93% of the CI width gap to the Oracle benchmark.
- **LURE Weights Eliminate Selection Bias**: When non-uniform active sampling is deployed, naive empirical averages incur a systematic bias of $10^{-2}$ (1%–2% accuracy shift); LURE-weighted aggregation ensures zero-mean error across the entire sampling trajectory.

## Highlights & Insights
- **Bridging Gambling-Theoretic e-Processes with Active Learning**: Active testing traditionally suffers from distribution shifts that break classical i.i.d. concentration inequalities; Celeus constructs an inverse-probability-weighted compound signal whose single-step conditional expectation is strictly invariant, cleanly unlocking hedged supermartingale guarantees.
- **Zero-Shot Proxy Architecture**: Rather than requiring task-specific fine-tuning or distillation, Celeus shows that general-purpose open-source models (7B/8B) naturally provide sufficient correlative signal on sample difficulty to suppress residual variance across 70B dense and MoE models.
- **Distribution-Free and Nonparametric**: Aside from requiring bounded evaluation metrics (standard for 0-1 accuracy, normalized Likert scores, or clipped cross-entropy), the framework operates without parametric distributional assumptions, providing turnkey applicability to LLM-as-a-judge pipelines.

## Limitations & Future Work
- **Surrogate Pre-Inference Overhead**: While target model queries and manual annotations are significantly curtailed, Celeus requires running the 7B surrogate across the entire candidate pool offline to generate proxy scores. In multi-million sample pools, this inference overhead warrants batching or cascading.
- **Finite-Pool Closed-World Assumption**: Current proofs depend on sampling without replacement from a fixed pool $\mathcal{D}_N$. Extending guarantees to open streaming queries or drifting online distributions requires generalizing the Hoeffding population term $\Delta_N$ via phi-mixing or Markov chain concentration bounds.
- **Continuous Score Clipping in Generative Benchmarks**: For open-ended generative quality scores, bounding parameters $[L, U]$ must be tuned prudently to avoid wide initial scaling ranges that slow down supermartingale wealth accumulation.

## Related Work & Insights
- **vs Cer-Eval**: Cer-Eval seeks variance reduction via adaptive tree partitioning, but dynamic re-clustering breaks underlying martingale assumptions, failing anytime validity (16.1% miscoverage). Celeus maintains rigorous coverage via foundational e-process theory (2.1% miscoverage).
- **vs Prediction-Powered Inference (PPI / PPI++)**: PPI utilizes unlabeled data and machine predictions to produce asymptotic intervals, but relies heavily on large-sample central limit theorems without anytime-valid sequential stopping guarantees. Celeus provides finite-sample anytime validity under continuous monitoring.
- **vs Active Testing (LURE / ASE)**: Classical active testing focuses on asymptotic unbiased variance reduction, lacking non-asymptotic confidence sequences under adaptive stopping. Celeus embeds LURE weighting within an anytime-valid hedged capital framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Seamlessly integrates e-process test inversion with active testing and surrogate approximation, resolving the open contradiction between adaptive stopping and statistical validity in LLM evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage spanning multiple benchmarks, diverse target/surrogate pairings, empirical miscoverage stress tests, and granular variance component analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical exposition, from conditional unbiased signal derivation to variance optimization and supermartingale wealth bounding.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable, statistically principled, and cost-effective framework for industrial-scale LLM benchmarking, early stopping, and certification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Efficient Evaluation of LLM Performance with Statistical Guarantees](efficient_evaluation_of_llm_performance_with_statistical_guarantees.md)
- [\[NeurIPS 2026\] Hidden Measurement Error in LLM Pipelines Distorts Annotation, Evaluation, and Benchmarking](hidden_measurement_error_in_llm_pipelines_distorts_annotation_evaluation_and_ben.md)
- [\[NeurIPS 2026\] Efficient Benchmarking Is Just Feature Selection and Multiple Regression](efficient_benchmarking_is_just_feature_selection_and_multiple_regression.md)
- [\[ICLR 2026\] Fewer Battles, More Gain: An Information-Efficient Framework for Arena-based LLM Evaluation](../../ICLR2026/llm_evaluation/fewer_battles_more_gain_an_information-efficient_framework_for_arena-based_llm_e.md)
- [\[NeurIPS 2026\] From Uncertain Judgments to Calibrated Rankings: Conformal Elo Estimation for LLM Evaluation](https://en.papernotes.org/NeurIPS2026/llm_evaluation/from_uncertain_judgments_to_calibrated_rankings_conformal_elo_estimation_for_llm/)

</div>

<!-- RELATED:END -->
