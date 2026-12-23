---
title: >-
  [Paper Note] Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting
description: >-
  [AAAI 2027][Time Series][Conformal Calibration] LaCQF learns nominal quantiles, warm-starts cell-specific margins, and separately adapts both sides of multivariate forecast intervals.
tags:
  - AAAI 2027
  - Time Series
  - Conformal Calibration
  - Quantile Regression
  - Online Calibration
content_hash: 8e1e0fa2f0768148
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile/) for clean math rendering, diagrams, and cross-venue search.

# Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2612.07369](https://arxiv.org/abs/2612.07369)  
**Area**: Time Series  
**Keywords**: probabilistic forecasting, conformal calibration, quantile regression, online calibration, coverage  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile/](https://en.papernotes.org/AAAI2027/time_series/coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile/)  

## TL;DR

LaCQF treats the two tails of a multivariate, multi-step forecast separately: it first fits the nominal quantiles, initializes cell-specific margins on the validation split, and then adapts each side in deployment based on its miss rate, achieving average coverage of 0.897 against a target of 0.90 across eight benchmarks with fixed backbone weights.

## Background & Motivation

A time-series prediction interval answers two questions: how often does it contain the future observation, and how wide does it have to be to achieve that coverage? Conformal quantile regression (CQR) uses held-out residuals to calibrate quantile forecasts, but a fixed correction can go stale under distribution shift. A single correction shared by all horizons and variables also masks differences in forecasting difficulty.

Adaptive conformal inference (ACI) adjusts the interval as observations arrive. The symmetric version used in the paper updates one radius: even if almost all recent misses come from the upper tail, it expands the lower side as well. This can reduce the overall miss rate while spending extra width on a side that was already covering adequately.

**Core Idea**: Find the narrowest interval under separate lower- and upper-tail coverage constraints, use the same quantile targets to explain training and deployment feedback, and let validation-based initialization account for differences across cells.

## Method

### Overall Architecture

Given a historical window, LaCQF outputs $H\times V$ pairs of calibrated interval endpoints for $H$ future steps and $V$ variables. Calibration-aware training fits the raw quantiles; the per-cell warm start estimates initial margins on the validation split; per-side online updates run only after the actual observations arrive and affect subsequent windows without changing the backbone weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training windows and labels"] --> B["Calibration-aware<br/>training"]
    B --> C["Per-cell warm start"]
    V["Validation windows and labels"] --> C
    C --> D["Current prediction interval"]
    B -->|Frozen backbone| D
    X["Current historical window"] --> D
    D -->|Once observations arrive| E["Per-side online update"]
    E --> F["Margins for the next window"]
```

### Key Designs

**1. Calibration-aware training: fit the same quantiles that the coverage constraints target**

Section 3 starts with a fixed backbone and a cell representing one horizon step and one variable. Each margin is added to its raw quantile. Raising the lower endpoint or lowering the upper endpoint narrows the interval, but the former puts more observations below the lower endpoint and the latter puts more above the upper endpoint. Capping the miss probability on each side at $\alpha/2$ bounds the sum of the two tail probabilities.

When the score distributions are continuous and the violation probabilities strictly monotone near the target, the narrowest feasible interval lies on both constraint boundaries (Proposition 1). Minimizing the pinball loss on each side's residuals at the corresponding quantile level yields the same pair of margins. The derivative of the expected loss with respect to the margin carries the sign of the excess miss rate, so there is no need to estimate a symmetric radius and then guess which side to move.

The training loss (Equation 6) combines pinball loss on the raw quantiles, one calibration term per side, and a quantile-crossing penalty. Each calibration term includes half the interval width plus $2/\alpha$ times the positive excess distance on that side. The two terms sum to the Winkler interval score. With equal side weights, the width term pulls the endpoints together and the miss term pushes back according to the miss frequency. Theorem 1 shows that, for noncrossing population bounds and nonzero equal calibration weights, only $2/\alpha$ keeps this balance at the nominal tail probability. A finite-capacity forecaster can still incur approximation error.

**2. Per-cell warm start: estimate the baseline difficulty at each horizon and variable**

After training, the backbone is frozen. For each cell in each validation window, the score is the larger of the raw lower endpoint minus the observation and the observation minus the raw upper endpoint. The method takes the empirical $1-\alpha$ quantile across windows for that cell and clips it at zero. It adds that value to the upper endpoint and its negative to the lower endpoint.

The starting margins thus vary across cells but expand both sides equally within a cell; the two tails are not fitted separately at this stage. The experiments use linear interpolation without a finite-sample rank correction, with about 36 scores per cell from non-overlapping windows, so the exact classical split-conformal guarantee does not directly apply. Appendix A, Proposition A2, gives the finite-sample guarantee with the appropriate rank correction under exchangeability. The validation split is also used for early stopping.

**3. Per-side online update: preserve the cell profile and shift the two sides independently**

Online calibration does not re-estimate a separate correction for each cell. It pools each side's miss indicators from the current window and applies the same shift to all horizons and variables on that side.

The method scores predictions with the pre-update margins, then averages lower- and upper-tail miss indicators separately across the batch and all cells. An exponential moving average (EMA) smooths each mean, giving $\bar F_{\mathrm{lo}}$ and $\bar F_{\mathrm{hi}}$. With online step size $\gamma$ and elementwise projection $\Pi$, Equation (8) gives the updates:

$$
\begin{aligned}
q_{\mathrm{lo}}^{+}&=\Pi_{\mathrm{lo}}\!\left[q_{\mathrm{lo}}-\gamma(\bar F_{\mathrm{lo}}-\alpha/2)\mathbf{1}\right],\\
q_{\mathrm{hi}}^{+}&=\Pi_{\mathrm{hi}}\!\left[q_{\mathrm{hi}}+\gamma(\bar F_{\mathrm{hi}}-\alpha/2)\mathbf{1}\right].
\end{aligned}
$$

For example, too few lower-tail misses cause the lower margin to rise and the lower endpoint to tighten, even if the upper side still needs to expand. Differences between cell margins are preserved except where projection clips them. By default, projection prevents the interval from contracting past the raw endpoints; some datasets use a relaxed constraint. “Dual ascent” describes the update form: the variables being moved are the margins added directly to the endpoints, not separately optimized multipliers.

Theorem 2 connects this shared shift to the training loss. With equal side weights and the crossing penalty inactive, the gradient along the shared-shift direction is proportional to the pooled coverage residual. If the gradient step size is $\eta$, setting $\gamma=(\lambda_{\mathrm{pin}}+2\lambda_{\mathrm{cal}}/\alpha)\eta$ and using the same initial state, stream, projection, and EMA makes the two updates identical at every step. This equivalence does not cover independently computed cellwise gradients or different initial states.

### A Worked Example

At target coverage 0.90, each side has a miss budget of 0.05. Suppose the smoothed lower-tail and upper-tail miss rates are 0.02 and 0.09, respectively, and the step size is 0.10. If projection is inactive, the lower margin increases by 0.003 and the upper margin by 0.004 for the next window: both endpoints move up instead of expanding symmetrically. These numbers illustrate the update direction, not an experimental result.

### Loss & Training

The experimental backbone uses reversible instance normalization (RevIN), splits the series into trend and seasonal components, applies a linear autoregressive head to each component, sums the forecasts, and restores the original scale. The default pinball, lower-side, upper-side, and crossing weights are 1.0, 0.1, 0.1, and 0.05, respectively. Training uses a lookback of 336, a default forecast horizon of 96, a batch size of 32, at most 500 AdamW steps, an initial learning rate of $10^{-3}$, and validation-based early stopping.

## Key Experimental Results

### Main Results

Table 3 holds the trained LaCQF backbone weights fixed for each dataset and seed, changing only the calibration rule. The results below aggregate eight datasets and three seeds. EC is the fraction of test cells whose interval contains the observation, with a target of 0.90. MPIW is mean prediction interval width. WS averages the width plus $2/\alpha$ times the distance outside the interval. A dash indicates a metric not reported in the source.

| Calibration rule | EC (target 0.90) | MPIW | WS |
|---|---:|---:|---:|
| No calibration (NC) | 0.879 ± 0.002 | 1.430 | 2.149 |
| Split conformal (SC) | 0.857 ± 0.003 | 1.436 | 2.226 |
| ACI | 0.855 ± 0.003 | 1.436 | 2.233 |
| SC with finite-sample correction | 0.904 | 1.725 | 2.293 |
| Per-side static calibration | 0.846 | — | 2.423 |
| LaCQF | 0.897 ± 0.002 | 1.490 | 2.132 |

With backbone weights held fixed, LaCQF has the coverage closest to 0.90, at 0.897, and the lowest Winkler score in the table, at 2.132. Uncorrected SC, ACI, and NC have narrower intervals but lower coverage. Corrected SC and LaCQF are closer in coverage but do not match exactly. LaCQF does not have the lowest WS in the system-level comparison across different backbones (Table 1).

### Ablation Study

The following rows from Table 6 each change one loss weight. Results are means over eight datasets (seed 2026).

| Config | EC (target 0.90) | MPIW | WS |
|---|---:|---:|---:|
| Default weights | 0.899 | 1.504 | 2.136 |
| Remove pinball term | 0.899 | 1.503 | 2.136 |
| Remove crossing penalty | 0.899 | 1.504 | 2.136 |
| Set lower-side weight to 0 | 0.886 | 1.489 | 2.189 |
| Set upper-side weight to 0 | 0.889 | 1.463 | 2.185 |
| Set upper-side weight to 0.5 | 0.881 | 1.481 | 2.214 |

### Key Findings

- Removing the pinball term with equal side weights did not change the reported EC, but this is an empirical finding; the main statement of Theorem 1 assumes a positive pinball weight. Removing the crossing penalty also left reported EC unchanged, but occasional endpoint crossings occurred.
- ETTh1 shows little short-horizon advantage: at $H=8$, LaCQF and SC have WS of 2.26 and 2.25, respectively, compared with 4.98 and 7.46 at $H=720$ (Table 4). This contrast does not imply gains of the same size on every dataset.
- Pooling is not uniformly better. Switching from pooled to per-cell updates on JenaClimate changes EC/WS from 0.903/2.847 to 0.916/2.828 (Table 5): the score improves, but coverage moves farther from 0.90.

## Highlights & Insights

- The useful distinction is between where forecasting is difficult and which side is currently miscalibrated. Validation data gives the cell profile, while test-time feedback updates only two shared offsets instead of estimating an online trend from one hit or miss per cell per window.
- Theorem 3 expresses accumulated residuals in the unprojected update as the difference between the ending and starting margins, then bounds the EMA error separately. Under conditions including bounded scores, this gives an average tracking bound of order $O(1/(\gamma T))$. The projected proof only handles projection that prevents excessive contraction without imposing a finite outward cap. It bounds excessive average misses but does not guarantee that overcoverage disappears.
- In Table 7, different initial margins can produce similar coverage, yet Traffic has a maximum cellwise margin difference of 5.36. This is empirical agreement between outcomes, not the same-initial-state iterate identity in Theorem 2 or evidence of convergence to a common tensor.

## Limitations & Future Work

- The guarantee is not per-cell, per-window, or joint across horizons. Pooling can hide drift confined to a few variables. Sharing updates within variable groups is a compromise worth testing.
- The main text describes general box projections, but the projected proof in Appendix A uses the default $q_{\max}=\infty$. A finite outward cap invalidates the proof's inequality, so the same conclusion does not follow. Appendix B.5 also describes a negative lower margin as raising the lower endpoint, contrary to the additive definition; this note follows Equation (8) and the additive definition.
- The main ACI comparison fixes its step size at 0.01, whereas LaCQF uses dataset-specific settings. The appendix reports a preliminary ACI step-size sweep, not a full equal-budget comparison. The paper also does not benchmark the full Conformal PID or EQCI methods.

## Related Work & Insights

- **vs CQR / SC**: Classical CQR sets a symmetric correction from held-out scores. The per-cell SC baseline already captures differences across cells; LaCQF additionally moves the two sides independently after test feedback arrives. Finite-sample rank correction and online feedback should be compared separately.
- **vs ACI**: Both methods use miss feedback. Coupling the sides into one radius, removing smoothing, and leaving projection inactive recovers the ACI radius recursion with step size $\gamma/2$ in the single-cell, single-example setting (Corollary 1).
- **vs Conformal PID / EQCI**: Asymmetric online quantile feedback is not new. This paper's distinction is the common coverage-constraint view of the training loss, warm start, and deployment update, along with an explicit correspondence between step sizes.

## Rating

- Novelty: 4/5. It links established quantile and online calibration ideas through one training objective and an explicit derivation.
- Experimental Thoroughness: 4/5. Eight benchmarks and a fixed-weight comparison provide useful evidence, but full recent online methods are missing.
- Writing Quality: 4/5. The three phases and theoretical thread are clear; wording around projection scope and margin signs needs care.
- Value: 4/5. The method is relevant to multi-step settings with an existing quantile forecaster and feedback after deployment.
