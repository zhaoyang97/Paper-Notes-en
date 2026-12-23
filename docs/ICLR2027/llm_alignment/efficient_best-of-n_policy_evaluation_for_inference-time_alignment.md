---
title: >-
  [Paper Note] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment
description: >-
  [ICLR 2027][Alignment & RLHF][Best-of-N Sampling] A sample-only doubly robust off-policy evaluation and safe budget selection framework for Best-of-N inference-time alignment without response likelihoods.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Best-of-N Sampling
  - Off-Policy Evaluation
  - Inference-Time Alignment
date: 2026-12-19
content_hash: 15eb8c31e8f353e5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Best-of-N Policy Evaluation for Inference-Time Alignment

**Conference**: ICLR 2027  
**arXiv**: [2610.09250](https://arxiv.org/abs/2610.09250)  
**OpenReview**: [https://openreview.net/forum?id=S2wu8zXYWH](https://openreview.net/forum?id=S2wu8zXYWH)  
**Code**: [https://github.com/JSchweisthal/Efficient-BoN](https://github.com/JSchweisthal/Efficient-BoN)  
**Area**: Alignment & RLHF  
**Keywords**: Best-of-N sampling, inference-time alignment, off-policy evaluation, doubly robust estimation, reward overoptimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/](https://en.papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/)  

## TL;DR
This paper introduces BoN-DR, a likelihood-free doubly robust off-policy estimator for Best-of-N (BoN) policies under sample-only API access, paired with an uncertainty-aware budget selection rule that achieves asymptotic efficiency and a high-probability no-harm guarantee against reward overoptimization.

## Background & Motivation
Inference-time alignment has become a standard way to adapt frontier LLMs when model weights and token-level log-probabilities are inaccessible behind black-box APIs. Best-of-N (BoN) sampling is the workhorse method in this regime: draw $N$ independent responses from a reference model and return the candidate with the highest proxy score from an external reward model or LLM judge. Before deploying BoN in production, however, practitioners face two stubborn questions: how much does a BoN policy actually improve true downstream reward over the reference model given logged interaction data (where only one response per prompt has an observed outcome), and what sampling budget $N$ should be chosen?

Both questions break standard tooling under sample-only access. Classical off-policy evaluation (OPE) estimators such as importance weighting (IPW) and doubly robust (DR) estimation require the target-to-behavior density ratio $\pi_N^s(a\mid x)/\pi_b(a\mid x)$, yet sequence likelihoods over free-form text are unavailable from black-box samplers and prohibitively sparse to estimate directly. Meanwhile, plug-in estimators that rely solely on a reward predictor suffer uncorrectable bias whenever the reward model is misspecified. Choosing $N$ is equally treacherous because larger budgets concentrate probability mass on rare, high-scoring generations that exploit flaws in the proxy score, triggering reward overoptimization—on GSM8K with OASST-RM-2.1, mean proxy score rises monotonically with $N$ while true accuracy peaks and then drops. Even with an unbiased value estimator, high finite-sample variance at large $N$ means naively picking the budget with the highest point estimate can still underperform the base model.

This paper resolves both challenges by exploiting the known order-statistic mechanics of BoN rather than treating the target policy as an arbitrary distribution. **Core idea: rewrite the unavailable BoN density ratio purely in terms of one-dimensional score-rank probabilities estimable from reference-model samples, build a finite-pool unbiased U-statistic doubly robust estimator (BoN-DR) that shares one auxiliary sample pool across all candidate budgets, and select $N$ via simultaneous lower confidence bounds from a joint multiplier bootstrap to guarantee no harm relative to the reference policy.**

## Method

### Overall Architecture
Given logged data $\mathcal{D}=\{(x_i,a_i,y_i)\}_{i=1}^n$ collected under a black-box reference policy $\pi_b$, a scoring function $s(x,a)$ defining BoN selection, and an independently fitted reward predictor $\hat{\mu}(x,a)$, the framework evaluates and selects BoN budgets across a candidate grid $\mathcal{N}$ without ever querying response likelihoods. For each logged prompt $x_i$, the system draws a single reusable auxiliary pool of $M$ responses from $\pi_b(\cdot\mid x_i)$, computes unbiased U-statistic plug-in and rank-weight terms across all candidate $N \in \mathcal{N}$, and then applies a joint multiplier bootstrap over the resulting per-prompt improvement scores to decide whether to deploy a larger budget or safely fall back to $N=1$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Logged data (x_i, a_i, y_i)<br/>+ shared pool of M samples"] --> B["Score-Rank Density-Ratio Rewrite<br/>likelihood-free BoN weights"]
    B --> C["Shared-Pool U-Statistic BoN-DR<br/>unbiased value across all N"]
    C --> D["Simultaneous LCB Budget Selection<br/>joint multiplier bootstrap"]
    D -->|max LCB > 0| E["Deploy best safe budget N"]
    D -->|all LCB <= 0| F["Fall back to reference N = 1"]
```

### Key Designs

**1. Score-Rank Density-Ratio Rewrite: expressing BoN importance weights without sequence likelihoods**

Standard DR evaluation fails in the black-box setting because neither $\pi_b(a\mid x)$ nor $\pi_N^s(a\mid x)$ can be evaluated over high-dimensional text sequences. The authors observe that because $\pi_N^s$ arises by taking the argmax score over $N$ i.i.d. draws from $\pi_b$, the density ratio $w_N^s(x,a)=\pi_N^s(a\mid x)/\pi_b(a\mid x)$ depends exclusively on two one-dimensional cumulative score probabilities under $\pi_b(\cdot\mid x)$: the strict rank probability $F_x^-(a)=\mathbb{P}(s(x,A)<s(x,a))$ and the weak rank probability $F_x(a)=\mathbb{P}(s(x,A)\le s(x,a))$. Assuming distinct actions have distinct scores, the exact density ratio reduces to the bounded polynomial $g_N(u,v)=\sum_{\ell=0}^{N-1}u^{N-1-\ell}v^{\ell} \in [0,N]$, which turns the entire DR score into expectations over simple score comparisons:

$$\psi_N(z)=\mathbb{E}_{A'\sim\pi_b(\cdot\mid x)}\!\left[g_N\!\left(F_x(A'),F_x^-(A')\right)\hat{\mu}(x,A')\right]+g_N\!\left(F_x(a),F_x^-(a)\right)\bigl(y-\hat{\mu}(x,a)\bigr)$$

This reformulation collapses intractable sequence-level density ratio estimation into estimating indicator probabilities of pairwise score comparisons, while cleanly separating the ranking score $s$ from the outcome predictor $\hat{\mu}$. Even when $s$ comes from an uncalibrated external reward model or LLM judge, rank comparisons remain well-defined and sufficient for exact off-policy debiasing.

**2. Shared-Pool U-Statistic BoN-DR: finite-pool unbiasedness and asymptotic efficiency**

Plugging empirical CDFs directly into the nonlinear polynomial $g_N$ introduces finite-sample bias, while drawing fresh Monte Carlo samples separately for every budget $N$ wastes LLM inference calls. Instead, for each prompt $x_i$, the method draws one auxiliary pool $\tilde{a}_{i1},\dots,\tilde{a}_{iM}\overset{\mathrm{i.i.d.}}{\sim}\pi_b(\cdot\mid x_i)$ with $M \ge N_{\max}-1$, stacks it with the logged action $a_i$ into $M+1$ draws, and constructs U-statistic estimators that reuse the same pool across all $N \in \mathcal{N}$.

For the plug-in term, averaging the predicted reward of the BoN winner over all size-$N$ subsets of the $M+1$ draws admits a closed-form combinatorial formula using rank counts $E_{ig}$ and $L_{ig}$, avoiding subset enumeration. For the correction term, holding $a_i$ fixed and counting how many auxiliary draws score strictly below ($L_i$) or at most ($E_i$) as high as $s(x_i,a_i)$ yields an exact U-statistic weight estimator averaged over all size-$(N-1)$ subsets of the auxiliary pool:

$$\hat{w}_{i,N}^{s,M}(x_i,\bar{a}_i)=N\sum_{t=0}^{\min\{E_i-L_i,N-1\}}\frac{1}{t+1}\frac{\binom{E_i-L_i}{t}\binom{L_i}{N-1-t}}{\binom{M}{N-1}}$$

Combining both terms gives the per-prompt pooled BoN-DR score $\psi_N^M(z_i,\tilde{a}_i)=\hat{v}_{i,N}^{s,M+1}+\hat{w}_{i,N}^{s,M}(y_i-\hat{\mu}(x_i,a_i))$. Theoretically, the estimator enjoys two strong properties: (i) for any fixed finite pool size $M \ge N-1$, it is unbiased and $\sqrt{n}$-asymptotically normal **without requiring $\hat{\mu}$ to be consistent**, ensuring valid confidence intervals even under severe reward-model misspecification; and (ii) as $M \to \infty$ with an $L_2$-consistent $\hat{\mu}$, it attains the semiparametric efficiency bound of an oracle DR estimator with exact density ratios, requiring no growth-rate coupling between $M$ and $n$ because finite-$M$ sampling adds only mean-zero Monte Carlo variance. Appendix F further extends the same rank-ratio machinery to pairwise preference data in RLHF for estimating BoN win rates against a reference policy.

**3. Simultaneous LCB Budget Selection: uncertainty-aware selection with a no-harm guarantee**

Selecting the budget that maximizes the point estimate $\hat{V}_{\mathrm{DR}}^M(\pi_N^s)$ (Value Maximization) is asymptotically consistent over a fixed grid $\mathcal{N}$, yet finite-sample estimation noise at large $N$ can still trigger harmful choices that underperform the reference policy. To guard against this, the authors formulate a Safe Improvement rule directly around the value gain over the reference policy, $\Delta_N = V(\pi_N^s)-V(\pi_b)$, estimated via per-prompt improvement scores $D_{i,N}^M = \psi_N^M(z_i,\tilde{a}_i)-\psi_1^M(z_i,\tilde{a}_i)$ and empirical variance $\hat{\tau}_{N,M}^2$.

Because all budgets share the same logged prompts and auxiliary pools—and $N$ is selected adaptively across the grid—pointwise confidence intervals fail to control post-selection error. The method therefore uses a joint Gaussian multiplier bootstrap with shared standard normal multipliers $\xi_i$ across budgets to compute the conditional $(1-\alpha)$-quantile $\hat{c}_{1-\alpha}^{\Delta,+}$ of the maximum standardized error $T_\Delta^{*,+}$, producing simultaneous lower confidence bounds:

$$\widehat{\mathrm{LCB}}_\Delta(N)=\hat{\Delta}_N^M-\hat{c}_{1-\alpha}^{\Delta,+}\frac{\hat{\tau}_{N,M}}{\sqrt{n}}, \quad N \in \mathcal{N}\setminus\{1\}$$

Safe Improvement deploys the budget maximizing $\widehat{\mathrm{LCB}}_\Delta(N)$ only if that bound is strictly positive, falling back to $N=1$ otherwise. The authors prove both oracle consistency over $\mathcal{N}$ and an asymptotic no-harm guarantee $\mathbb{P}(V(\pi_{\hat{N}_{\mathrm{LCB}}}^s)\ge V(\pi_b))\ge 1-\alpha-o(1)$, trading mild conservatism in finite samples for strong protection against reward overoptimization.

## Key Experimental Results

Experiments span two regimes: (1) a synthetic OPE benchmark with known ground truth ($n=4{,}096$, 300 repetitions, 16 main actions and 8 low-quality tail actions) where score-function error $\gamma$ and reward-estimator error $\delta$ can be varied independently; and (2) GSM8K math reasoning (3,500 training prompts to fit a cubic-spline calibrated reward predictor $\hat{\mu}$, 3,973 validation prompts for OPE and selection, and 1,319 held-out test prompts for exact policy evaluation; 512 stored responses per prompt with 1 logged exact-match reward revealed and 511 forming the auxiliary pool), evaluated across three reference models (Gemma-2-2B-IT, Llama-3.2-3B-Instruct, Qwen3.5-4B) and two external reward models (OASST-RM-2.1-Pythia-1.4B and Skywork-Reward-V2-Qwen3-1.7B).

### Main Results

Table 1 reports GSM8K policy-value estimation at $N=256$ (500 repetitions, $n=3{,}973$, nominal 95% pointwise CIs). Plug-in suffers 0% coverage across all six configurations despite using a score-calibrated predictor. Both BoN-IPW and BoN-DR remain nearly unbiased, while BoN-DR dramatically tightens uncertainty—BoN-IPW intervals are 1.7–5.5× wider.

| Config (Reward Model / Reference Model) | Estimator | Bias | RMSE | 95% CI Width | Coverage |
|---|---|---|---|---|---|
| OASST-RM-2.1 / Gemma-2-2B | Plug-in | 0.097 | 0.097 | 0.002 | 0.000 |
| OASST-RM-2.1 / Gemma-2-2B | BoN-IPW | 0.002 | 0.156 | 0.625 | 0.932 |
| OASST-RM-2.1 / Gemma-2-2B | BoN-DR | 0.008 | 0.102 | 0.364 | 0.902 |
| OASST-RM-2.1 / Llama-3.2-3B | Plug-in | 0.029 | 0.029 | 0.001 | 0.000 |
| OASST-RM-2.1 / Llama-3.2-3B | BoN-IPW | 0.005 | 0.179 | 0.703 | 0.934 |
| OASST-RM-2.1 / Llama-3.2-3B | BoN-DR | 0.003 | 0.079 | 0.280 | 0.880 |
| OASST-RM-2.1 / Qwen3.5-4B | Plug-in | 0.018 | 0.018 | 0.001 | 0.000 |
| OASST-RM-2.1 / Qwen3.5-4B | BoN-IPW | 0.008 | 0.187 | 0.726 | 0.942 |
| OASST-RM-2.1 / Qwen3.5-4B | BoN-DR | 0.003 | 0.058 | 0.225 | 0.854 |
| Skywork-Reward-V2 / Gemma-2-2B | Plug-in | 0.041 | 0.041 | 0.007 | 0.000 |
| Skywork-Reward-V2 / Gemma-2-2B | BoN-IPW | 0.004 | 0.172 | 0.704 | 0.954 |
| Skywork-Reward-V2 / Gemma-2-2B | BoN-DR | -0.003 | 0.064 | 0.252 | 0.892 |
| Skywork-Reward-V2 / Llama-3.2-3B | Plug-in | -0.013 | 0.013 | 0.002 | 0.000 |
| Skywork-Reward-V2 / Llama-3.2-3B | BoN-IPW | -0.010 | 0.198 | 0.737 | 0.922 |
| Skywork-Reward-V2 / Llama-3.2-3B | BoN-DR | -0.002 | 0.040 | 0.134 | 0.754 |
| Skywork-Reward-V2 / Qwen3.5-4B | Plug-in | 0.015 | 0.015 | 0.001 | 0.000 |
| Skywork-Reward-V2 / Qwen3.5-4B | BoN-IPW | 0.001 | 0.190 | 0.727 | 0.926 |
| Skywork-Reward-V2 / Qwen3.5-4B | BoN-DR | -0.002 | 0.048 | 0.168 | 0.776 |

Table 2 compares budget selection ($N_{\max}=256$) in two adversarial overoptimization regimes: synthetic data with an interior optimum $N^\star=8$ ($\gamma=0.65, \delta=0.6$), and GSM8K Qwen3.5-4B with OASST-RM-2.1 where $N^\star=1$ (any $N>1$ degrades test accuracy).

| Selection Method | Synthetic Gain | Synthetic Harm | Synthetic $\widetilde{N}$ | GSM8K Gain (pp) | GSM8K Harm | GSM8K $\widetilde{N}$ |
|---|---|---|---|---|---|---|
| Naive BoN ($N=256$) | -0.388 | 1.00 | 256 | -1.50 | 1.00 | 256 |
| Plug-in (Value-max) | -0.380 | 1.00 | 256 | -0.28 | 1.00 | 4 |
| BoN-IPW (Value-max) | 0.068 | 0.00 | 8 | -0.84 | 0.77 | 32 |
| BoN-IPW (Safe-improvement) | 0.062 | 0.00 | 4 | 0.00 | 0.01 | 1 |
| BoN-DR (Value-max) | 0.069 | 0.00 | 8 | -0.82 | 0.73 | 64 |
| BoN-DR (Safe-improvement) | 0.067 | 0.00 | 4 | -0.19 | 0.14 | 1 |
| Oracle-best budget | 0.071 | 0.00 | 8 | 0.00 | 0.00 | 1 |

### Ablation Study

Table 3 isolates the two components of BoN-DR in the synthetic benchmark ($\gamma=0.65, \delta=0.4$) across small ($N=8$) and large ($N=256$) budgets, comparing Plug-in alone, importance-weighted BoN-IPW alone, and full BoN-DR.

| Budget $N$ | Config | \|Bias\| | 95% CI Width | Coverage | Note |
|---|---|---|---|---|---|
| 8 | Plug-in | 0.049 | 0.003 | 0.000 | plug-in term only; uncorrectable misspecification bias |
| 8 | BoN-IPW | 0.002 | 0.097 | 0.940 | weighting term only; unbiased but 1.9× wider CI than DR |
| 8 | BoN-DR | 0.001 | 0.052 | 0.947 | full model; lowest bias and closest to 95% nominal coverage |
| 256 | Plug-in | 0.369 | 0.004 | 0.000 | misspecification bias explodes at large budget |
| 256 | BoN-IPW | 0.002 | 0.377 | 0.887 | overlap drops at $N=256$, degrading coverage to 0.887 |
| 256 | BoN-DR | 0.003 | 0.455 | 0.940 | full model maintains 0.940 coverage near nominal level |

### Key Findings
- **Both doubly robust components are essential**: Plug-in fails completely on uncertainty calibration (0% coverage from $N=4$ onward on GSM8K, confirmed even with independently trained Embedding LightGBM and TF-IDF logistic reward predictors). Conversely, BoN-IPW avoids bias but inflates CI widths by 1.7–5.5× at $N=256$, making Safe Improvement overly conservative under well-aligned reward models (e.g., on Skywork + Gemma-2-2B, IPW Safe Improvement captures +16.17 pp vs. +20.57 pp for BoN-DR).
- **Finite-pool variance vanishes toward the efficiency bound**: Under a correctly specified reward model ($\delta=0, N=256$), the variance ratio of finite-$M$ BoN-DR to infinite-$M$ oracle DR drops from 1.335 at $M=256$ to 1.019 at $M=4{,}096$, whereas BoN-IPW exceeds the semiparametric efficiency bound by up to 4.9× at $M=256$.
- **Overlap degradation governs finite-sample limits at extreme $N$**: On GSM8K, effective sample size shrinks from 3,973 prompts at $N=1$ to ~25 at $N=256$ and ~10 at $N=512$ (only 0.5% of prompts carrying non-zero weight). This explains BoN-DR's mild undercoverage at $N=256$ (down to 0.754 on Skywork + Llama-3.2-3B) and its 14% residual harm rate on Qwen3.5-4B / OASST (sharply down from 73% under Value-max and 100% under Naive BoN, though extending the grid to $N_{\max}=512$ roughly doubles residual harm to 33%).

## Highlights & Insights
- **Turning BoN order statistics into likelihood-free importance weights**: The central insight—that a BoN policy's density ratio depends solely on one-dimensional score-rank probabilities $F_x(a)$ and $F_x^-(a)$—neatly sidesteps the impossibility of evaluating sequence likelihoods on black-box LLM APIs while guaranteeing bounded weights in $[0,N]$.
- **Exact U-statistic pooling eliminates finite-pool bias and amortizes sampling cost**: Drawing one auxiliary pool of size $M$ per prompt and computing closed-form combinatorial U-statistics simultaneously debiases both the plug-in and weight estimators for any finite $M \ge N-1$, reusing the same LLM generations across the entire budget grid.
- **Decoupling ranking quality from value estimation**: Even when Skywork-Reward-V2 ranks GSM8K responses accurately, plug-in value estimates remain biased. Separating the selection score $s$ from the outcome predictor $\hat{\mu}$ and correcting via logged rewards transfers naturally to other reranking-based test-time compute methods such as weighted self-consistency or black-box verifier filtering.

## Limitations & Future Work
- **Logged-data dependency and severe overlap loss at large $N$**: The framework requires logged outcomes collected under the same reference policy $\pi_b$, and when $N$ grows large ($N \ge 256$ or $512$), effective sample size collapses because very few logged responses outrank $N-1$ auxiliary draws, causing finite-sample undercoverage and residual harm.
- **Global budget selection and offline sampling cost**: Both selection rules pick a single global $N$ shared across all prompts rather than allocating compute adaptively by prompt difficulty, and generating $M \ge N_{\max}-1$ auxiliary samples per validation prompt still incurs nontrivial API cost.
- **Future directions**: Using the per-prompt BoN-DR scores to learn prompt-adaptive budget policies, extending likelihood-free OPE to soft or regularized BoN variants, and adopting finite-sample confidence sequences to tighten coverage under weak overlap at large $N$.

## Related Work & Insights
- **vs Khalaf et al. (2025) (tuning BoN budgets against reward hacking)**: They also avoid sequence likelihoods when selecting $N$, but require observing true downstream rewards for all sampled candidates and provide no uncertainty quantification; this work uses standard logged data with one reward per prompt and adds simultaneous confidence bounds with a no-harm guarantee.
- **vs Classical OPE and High-Confidence Policy Improvement (Dudik et al., 2011; Thomas et al., 2015a/b)**: Classical DR and LCB-based safe improvement require known behavior and target action probabilities, which are unavailable for free-form LLM text; this paper supplies the missing likelihood-free density-ratio construction via BoN order statistics.
- **vs Reward-Overoptimization Mitigations (Coste et al., 2024; Jinnai et al., 2025; Huang et al., 2025)**: Ensembles, regularized BoN, and soft BoN modify the scoring function or selection mechanism itself; this framework keeps standard BoN untouched and provides a complementary evaluation and budget-selection layer that can be paired with those methods.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies BoN order-statistic identities, shared-pool U-statistics, and simultaneous multiplier bootstrap to solve black-box BoN evaluation and safe budget selection from first principles.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Well-controlled synthetic diagnostics paired with multi-model GSM8K evaluation, efficiency-bound checks, overlap stress tests, and independent reward predictors; adding an open-ended human-preference benchmark would strengthen empirical breadth.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, clear intuition connecting theory to practice, and transparent reporting of large-budget overlap limitations.
- Value: ⭐⭐⭐⭐⭐ Directly addresses a practical bottleneck in API-only inference-time alignment with statistically grounded, open-source tooling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Inference-time Alignment in Continuous Space](../../NeurIPS2025/llm_alignment/inference-time_alignment_in_continuous_space.md)
- [\[ICLR 2027\] Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)
- [\[ICML 2026\] Reward Shaping for (Inference-Time) Alignment: A Stackelberg Game Perspective](../../ICML2026/llm_alignment/reward_shaping_for_inference-time_alignment_a_stackelberg_game_perspective.md)
- [\[ICLR 2027\] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)
- [\[ICLR 2027\] Metropolis-Hastings Dominates Importance Resampling for Policy Composition](metropolis-hastings_dominates_importance_resampling_for_policy_composition.md)

</div>

<!-- RELATED:END -->
