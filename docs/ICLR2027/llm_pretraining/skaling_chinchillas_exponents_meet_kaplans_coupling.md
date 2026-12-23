---
title: >-
  [Paper Note] Skaling: Chinchilla's Exponents Meet Kaplan's Coupling
description: >-
  [ICLR 2027][Pretraining][Scaling Laws] Introduces the Skaling law, adding a single outer coupling exponent k to Chinchilla's additive terms to cut extrapolation MAPE by 1.5-3x and enable 10x cheaper L-shape sparse profiling.
tags:
  - ICLR 2027
  - Pretraining
  - Scaling Laws
  - Compute-Optimal Allocation
  - L-Shape Profiling
date: 2026-12-19
content_hash: 5f8968ac96784ab6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/) for clean math rendering, diagrams, and cross-venue search.

# Skaling: Chinchilla's Exponents Meet Kaplan's Coupling

**Conference**: ICLR 2027  
**arXiv**: [2608.07222](https://arxiv.org/abs/2608.07222)  
**Paper**: [OpenReview](https://openreview.net/forum?id=AIy7MvmZLA)  
**Area**: Pretraining  
**Keywords**: Scaling Laws, LLM Pretraining, Coupling Exponent, Compute-Optimal Allocation, L-Shape Profiling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/](https://en.papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/)  

## TL;DR
This paper introduces the Skaling law, which adds a single outer coupling exponent $k$ to Chinchilla's independent power-law terms to eliminate systematic boundary bias, reduce extrapolation MAPE by $1.5$–$3\times$ while preserving closed-form compute-optimal allocation, and enable L-shape sparse profiling with roughly $10\times$ less compute.

## Background & Motivation
Modern large language model pretraining relies on neural scaling laws to extrapolate high-compute validation loss from small-scale runs and allocate compute between model size $N$ and training tokens $D$. While Kaplan et al. originally coupled $N$ and $D$ under a shared outer exponent, the field largely converged on Chinchilla's purely additive form, modeling reducible loss as a sum of two independent power laws. Empirical residual maps, however, reveal that Chinchilla fits the grid interior well yet develops large, oppositely signed saddle-shaped errors—reaching several percent—at data-scarce and heavily overtrained corners.

This failure stems from the functional form itself rather than fitting heuristics: an additive sum forces the mixed second derivative to vanish identically, assuming parameters and tokens act independently on loss. Existing attempts to capture interaction carry steep tradeoffs. Heavily parameterized laws such as the 9-parameter Farseer form are difficult to fit reliably on sparse or held-out grids and suffer larger data-extrapolation errors, whereas simply appending an additive product term creates a mathematical sign conflict between negative synergy and monotonic loss decrease. Meanwhile, conventional uniform log-spaced sweeps waste the vast majority of profiling FLOPs in the top-right corner of the $(N, D)$ grid.

By probing empirical loss surfaces directly with non-parametric derivative estimators, the authors establish that the mixed partial derivative is non-zero and predominantly negative across the entire grid, confirming genuine $N$–$D$ synergy. **Core idea: raise Chinchilla's sum of independent power laws to a single free outer coupling exponent $k$ (the Skaling form) to restore Kaplan-style interaction without sacrificing monotonicity or closed-form compute-optimal allocation, and exploit its asymptotic separability through an L-shape sparse profiling grid restricted to the low-compute edges.**

## Method

### Overall Architecture
The methodology follows four connected stages: first, diagnose whether empirical pretraining loss surfaces exhibit $N$–$D$ interaction without committing to a parametric ansatz; second, introduce the 6-parameter Skaling law that couples independent inner exponents through an outer exponent $k$ while retaining closed-form optimal allocation $D^*/N^*$; third, leverage the law's boundary asymptotics to replace dense uniform sweeps with an L-shape low-compute profiling grid; and finally, fit the law in log space to perform full-grid and high-compute extrapolation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretraining Run Grid (N, D, L)"] --> B["Non-Parametric Derivative Diagnostics<br/>MLS & GP estimate mixed derivatives to verify N-D coupling"]
    B --> C["Single-Exponent Coupled Form<br/>Independent inner exponents raised to outer exponent k"]
    C --> D["L-Shape Sparse Boundary Profiling<br/>Small-model D-band + short-horizon N-band"]
    D --> E["High-Compute Extrapolation & Optimal Allocation D*/N*"]
```

### Key Designs

**1. Non-Parametric Derivative Diagnostics: Testing $N$–$D$ coupling directly on the empirical loss surface**

Prior reconciliations of scaling discrepancies focused on parameter counting, warmup schedules, or optimizer tuning while leaving the additive functional form unquestioned. To test separability directly, the authors estimate log-space derivatives from measured runs using two mesh-free estimators—local Moving Least Squares (MLS) via distance-weighted Taylor polynomials and a global Gaussian Process (GP) with analytically differentiated RBF kernels—converting them to real-space derivatives to remove the irreducible floor $E$.

While first-order projections appear nearly separable with dominant same-variable power-law decay ($\alpha_N \approx \alpha_D \approx -1.3$) and small cross-slopes ($\gamma_N \approx 0.13$, $\gamma_D \approx 0.07$), the decisive mixed second derivative $\partial^2 L / \partial N \partial D$ is non-zero everywhere, decays as a power law ($a \approx b \approx -1.1$), and is predominantly negative. Scaling $N$ and $D$ jointly lowers loss more than scaling either axis alone, a synergy no additive law can represent. Using the same mesh-free surrogates, the authors also locate the model-free compute-optimal frontier where the log-slopes balance ($\partial \ln L / \partial \ln N = \partial \ln L / \partial \ln D$).

**2. Single-Exponent Coupled Form: Bridging Chinchilla's inner exponents with Kaplan's outer coupling**

To capture this negative mixed derivative with minimal complexity, Skaling keeps Chinchilla's independent inner exponents $(\alpha, \beta)$ and irreducible constant $E$, but raises the inner sum to a single free outer exponent $k$:

$$L(N, D) = \left(\frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}\right)^{k} + E$$

Setting $k=1$ recovers the purely additive Chinchilla law exactly, whereas $0 < k < 1$ restores Kaplan-style coupling without Kaplan's rigid constraint tying the inner exponents through $\alpha_N / \alpha_D$. Crucially, the authors show why multiplicative coupling beats appending an additive interaction term $G N^{-\mu} D^{-\nu}$: matching a negative mixed derivative forces $G < 0$, which eventually flips $\partial L / \partial N > 0$ at large $N$ and small $D$ and violates monotonicity. In Skaling, data dependence enters the size gradient only through the positive shared factor $(A N^{-\alpha} + B D^{-\beta})^{k-1}$, guaranteeing strict monotonic decrease for all $k > 0$ alongside a negative mixed derivative for $0 < k < 1$, while also explaining the asymmetric first-order cross-slopes.

For practical compute planning under a fixed budget $C = 6ND$, the monotone outer map $x \mapsto x^k + E$ rescales the loss without moving its minimizer. Stationarity still reduces to differentiating the inner sum to zero, so Skaling inherits Chinchilla's exact closed-form compute-optimal token-to-parameter ratio:

$$R_{\text{opt}} = \frac{D^*}{N^*} = 6^{\frac{\beta-\alpha}{\alpha+\beta}}\left(\frac{\beta B}{\alpha A}\right)^{\frac{2}{\alpha+\beta}} C^{\frac{\alpha-\beta}{\alpha+\beta}}$$

Although the algebraic formula is identical, the fitted coefficients $(A, B, \alpha, \beta)$ change substantially under coupling, shifting large-scale allocation recommendations to match the model-free MLS/GP gradient frontier.

**3. L-Shape Sparse Boundary Profiling: Reconstructing the full grid at $10\times$ lower compute**

Uniform log-spaced sweeps concentrate nearly all profiling FLOPs in the top-right corner where the largest models train on the longest horizons. Examining Skaling's asymptotic limits reveals that taking $D \to \infty$ isolates the size parameters $(A, \alpha)$ while taking $N \to \infty$ isolates the data parameters $(B, \beta)$; in practice, sweeping one axis at a small fixed value of the other already provides enough signal to anchor each decay rate.

The L-shape profiling strategy exploits this geometry by restricting training strictly to the cheapest edges of the compute grid: sweeping token volume $D$ only for the smallest models (the D-band) and sweeping model size $N$ only at the shortest token horizons (the N-band). Because Skaling's coupled form faithfully models how the surface bends away from these edges, fitting on the L-shape grid reproduces full-grid accuracy at up to $10\times$ lower profiling compute, whereas Chinchilla degrades severely when deprived of interior and high-compute runs.

### Loss & Training
Every scaling law is fitted by minimizing a Huber loss ($\delta = 0.05$) in log space, with amplitude coefficients $A$ and $B$ optimized on a log scale to neutralize multi-order-of-magnitude conditioning issues. Global optimization uses L-BFGS-B with analytic autograd gradients and 2000 basin-hopping restarts initialized from a Sobol quasi-random sequence; the authors verify that gradient-free BIPOP-CMA-ES (9 restarts) achieves identical fit quality out of the box without tuning. To investigate weak identifiability of the floor $E$, Appendix F also evaluates dominated-pair fitting, which cancels $E$ via pairwise loss differences over dominated pairs ($F_i \ge F_j, D_i \ge D_j, L_i < L_j$) and recovers $E$ afterward as the residual median. The authors' SK-Grid runs are trained in Meta Lingua using StepLaw power-law prescriptions for batch size and peak learning rate on a fixed mixture of 60% DCLM-Edu web text, 30% code, and 10% math.

## Key Experimental Results

### Main Results
Evaluations span 5-fold cross-validation on two pretraining grids—Farseer (404 runs, 100M–6.4B parameters, 1B–512B tokens) and SK-Grid (134 runs, 134M–4.9B parameters, 316M–316B tokens)—measuring interpolation $R^2$ ($\uparrow$) and MAPE ($\downarrow$, %) across interpolation, single-axis extrapolation ($N$ and $D$), and far extrapolation beyond both axes.

| Dataset & Grid | Fitting Compute (FLOPs) | Law | Interp. $R^2$ | Interp. MAPE | Ext. $N$ MAPE | Ext. $D$ MAPE | Far MAPE |
|---|---|---|---|---|---|---|---|
| Farseer (Full) | $5.0 \times 10^{22}$ | Chinchilla | 0.995 | $0.77 \pm 0.04$ | $1.48 \pm 0.03$ | $1.98 \pm 0.08$ | $2.46 \pm 0.19$ |
| Farseer (Full) | $5.0 \times 10^{22}$ | Farseer (9-param) | 0.982 | $1.73 \pm 0.45$ | $2.37 \pm 0.08$ | $4.13 \pm 1.36$ | $2.43 \pm 1.93$ |
| Farseer (Full) | $5.0 \times 10^{22}$ | **Skaling** | **0.998** | **$0.41 \pm 0.05$** | **$0.47 \pm 0.03$** | **$0.88 \pm 0.06$** | **$2.31 \pm 0.18$** |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | Chinchilla | 0.954 | $2.51 \pm 0.07$ | $4.32 \pm 0.13$ | $3.29 \pm 0.11$ | $9.82 \pm 0.48$ |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | Farseer (9-param) | 0.974 | $1.81 \pm 1.23$ | $2.07 \pm 1.72$ | $2.52 \pm 1.95$ | $2.37 \pm 1.33$ |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | **Skaling** | **0.995** | **$0.85 \pm 0.10$** | **$0.89 \pm 0.23$** | **$1.35 \pm 0.20$** | **$1.51 \pm 0.67$** |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | Chinchilla | 0.992 | $0.81 \pm 0.14$ | $0.83 \pm 0.11$ | $1.44 \pm 0.03$ | $5.17 \pm 0.28$ |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | Farseer (9-param) | 0.967 | $1.66 \pm 0.32$ | $0.90 \pm 0.49$ | $4.45 \pm 0.21$ | $3.98 \pm 1.25$ |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | **Skaling** | **0.998** | **$0.33 \pm 0.11$** | **$0.39 \pm 0.05$** | **$0.58 \pm 0.07$** | **$0.70 \pm 0.39$** |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | Chinchilla | 0.955 | $2.19 \pm 0.10$ | $6.09 \pm 0.24$ | $3.63 \pm 0.13$ | $14.63 \pm 0.39$ |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | Farseer (9-param) | 0.987 | $0.82 \pm 0.52$ | $1.19 \pm 0.82$ | $2.66 \pm 2.42$ | $4.64 \pm 1.31$ |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | **Skaling** | **0.998** | **$0.33 \pm 0.03$** | **$0.77 \pm 0.44$** | **$0.55 \pm 0.08$** | **$1.15 \pm 0.53$** |

In the operational iso-ratio compute extrapolation benchmark (holding out the 8 highest-compute runs across each of 14 constant-$D/N$ slices on Farseer, totaling 112 high-compute targets, while fitting each global law once on the low-compute remainder), Skaling delivers the lowest pooled error and highest stability:

| Law | Undertrained ($D/N=1.8$–$7$) MAPE | Optimal ($10$–$40$) MAPE | Overtrained ($56$–$158$) MAPE | All Setups $R^2$ | All Setups MAPE |
|---|---|---|---|---|---|
| Power law (per-ratio) | $1.32 \pm 0.87$ | **$0.77 \pm 0.39$** | $0.86 \pm 0.75$ | 0.95 | $0.99 \pm 0.69$ |
| Chinchilla | $1.52 \pm 0.80$ | $3.47 \pm 0.65$ | $1.94 \pm 0.66$ | 0.74 | $2.34 \pm 1.11$ |
| Farseer (9-param) | $0.46 \pm 0.20$ | $1.20 \pm 0.20$ | $0.73 \pm 0.23$ | 0.97 | $0.80 \pm 0.38$ |
| **Skaling** | **$0.45 \pm 0.21$** | $0.88 \pm 0.15$ | **$0.42 \pm 0.15$** | **0.98** | **$0.60 \pm 0.27$** |

### Ablation Study
The table below compares fitted coupling exponents $k$ and irreducible loss floors $E$ across primary and supplementary datasets (Farseer-code and the original Chinchilla measurements), clarifying how coupling strength governs accuracy gains:

| Dataset & Setup | Chinchilla $E$ | Skaling $k$ | Skaling $E$ | Extrapolation Behavior & Note |
|---|---|---|---|---|
| Farseer (Full) | $0.45 \pm 0.01$ | $0.41 \pm 0.01$ | $0.03 \pm 0.02$ | Strong coupling; single-axis MAPE cut by $2.2$–$3.1\times$ |
| Farseer (L-shape) | $0.59 \pm 0.01$ | $0.45 \pm 0.03$ | $0.05 \pm 0.06$ | Strong coupling; far-extrapolation MAPE drops from 9.82% to 1.51% |
| SK-Grid (Full) | $1.75 \pm 0.02$ | $0.31 \pm 0.02$ | $1.14 \pm 0.06$ | Strong coupling; far-extrapolation MAPE drops from 5.17% to 0.70% |
| SK-Grid (L-shape) | $2.16 \pm 0.02$ | $0.31 \pm 0.02$ | $1.18 \pm 0.12$ | Strong coupling; far-extrapolation MAPE drops from 14.63% to 1.15% |
| Farseer-code (Full) | $0.65 \pm 0.01$ | $0.77 \pm 0.03$ | $0.60 \pm 0.02$ | Weak coupling; Ext. $D$ MAPE improves from 0.60% to 0.26% |
| Chinchilla data (Full) | $1.91 \pm 0.02$ | $0.77 \pm 0.06$ | $1.85 \pm 0.01$ | Weak coupling; matches Chinchilla overall, slightly better Ext. $D$ (0.51% vs 0.63%) |

### Key Findings
- **High interpolation $R^2$ hides boundary failure**: Chinchilla achieves $0.992$–$0.995$ interpolation $R^2$ on full grids yet suffers $2$–$7\times$ larger extrapolation errors at grid boundaries; in iso-ratio compute extrapolation, it is actually weakest in the optimal band ($3.47\%$ MAPE, $R^2=0.47$).
- **Inductive bias beats parameter count**: The 9-parameter Farseer law underperforms the 6-parameter Skaling law across most extrapolation regimes (reaching $4.13\%$ and $4.45\%$ on data extrapolation) and breaks down under sparse or held-out grids where its sequential-difference pipeline cannot run.
- **Graceful fallback under weak coupling**: On Farseer and SK-Grid, fitted $k \approx 0.31$–$0.45$ reflects strong sub-additive coupling; on Farseer-code and original Chinchilla runs, $k \approx 0.77$–$0.90$ sits closer to additive, and Skaling smoothly matches Chinchilla because $k=1$ is nested inside it.
- **Material impact on compute-optimal allocation**: On Farseer, model-free MLS and GP gradients recover $D^*/N^* \propto C^{-0.15}$ and $C^{-0.14}$, closely matching Skaling's analytic exponent ($-0.11$) and contradicting Chinchilla's near-flat $+0.03$; extrapolated to $2 \times 10^{25}$ FLOPs, the recommended ratios diverge by over $10\times$ (20–40 vs $\sim 380$). However, the sign of this trend is dataset-dependent ($\alpha < \beta$ on Farseer vs $\alpha > \beta$ on SK-Grid).
- **Dominated-pair fitting mainly rescues Chinchilla**: Removing $E$ via pairwise differences cuts Chinchilla's far-extrapolation error substantially (e.g. $2.46\% \to 0.79\%$ on Farseer full), showing that poor floor identification drives much of Chinchilla's error, whereas Skaling gains no consistent benefit because its coupled shape already fits the surface well.

## Highlights & Insights
- **Model-free geometry before parametric ansatz**: Rather than guessing a new formula, the authors measure mixed derivatives directly with MLS and GP estimators to falsify additivity. Using empirical differential structure to rule out sign-conflicting parameterizations is an elegant, reusable diagnostic workflow.
- **Separating surface curvature from optimal allocation**: Raising $(A N^{-\alpha} + B D^{-\beta})$ to $k$ introduces negative synergy without breaking monotonicity, and because $x \mapsto x^k + E$ is strictly monotone, the stationarity condition $Z'(N)=0$ stays intact—giving extra expressivity at zero cost to analytic tractability.
- **Asymptotics-driven experimental design**: Turning boundary limits directly into the L-shape profiling grid cuts scaling-law discovery compute by an order of magnitude. The same edge-anchoring principle can transfer to multi-axis scaling problems such as data mixtures, MoE sparsity, or multimodal pretraining.

## Limitations & Future Work
- **Identifiability tradeoff between $k$ and $E$**: Because no runs reach loss saturation, a concave outer exponent ($k < 1$) absorbs curvature that additive models attribute to $E$, pushing $E$ near zero on Farseer ($0.03$). This should not be interpreted as a vanishing entropy floor and could introduce uncertainty at extreme scales.
- **Recipe-dependent coupling strength and allocation direction**: Hyperparameter policies (such as StepLaw vs original Chinchilla schedules), tokenizer vocabulary, and data mixtures alter both $k$ and whether $\alpha$ exceeds $\beta$, meaning practitioners must re-profile L-shape boundaries for each new architecture or corpus.
- **Scope limited to single-epoch pretraining loss**: The study evaluates cross-entropy validation loss on unique tokens; extending coupled exponents to multi-epoch data repetition, domain mixture weights, test-time compute, and downstream task metrics remains open.

## Related Work & Insights
- **vs Chinchilla (Hoffmann et al., 2022)**: Chinchilla is the $k=1$ special case of Skaling; adding one coupling exponent removes its saddle-shaped boundary residuals and cuts extrapolation error by $1.5$–$3\times$ while retaining the same closed-form allocation equation.
- **vs Kaplan et al. (2020)**: Kaplan introduced outer-exponent coupling but tied inner decay rates through $\alpha_N / \alpha_D$; Skaling keeps Kaplan's outer coupling while restoring Chinchilla's independent inner exponents.
- **vs Farseer (Li et al., 2025a)**: Farseer models $N$–$D$ interaction by making data terms functions of $N$ via 9 parameters; Skaling achieves better boundary and data extrapolation with 6 parameters and fits uniformly on sparse L-shape and scattered datasets.
- **vs Busbridge et al. (2025)**: Their distillation scaling work noted the untied outer-exponent form in a footnote for supervised baselines without controlled evaluation; this paper centers the $N$–$D$ interaction with derivative evidence, systematic cross-validation, and L-shape sampling.

## Rating
- Novelty: ⭐⭐⭐⭐ A single coupling exponent cleanly unifies Chinchilla and Kaplan and unlocks a principled L-shape sampling strategy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers four pretraining grids, 5-fold multi-regime extrapolation, iso-ratio compute extrapolation, dominated-pair ablations, and model-free derivative checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from geometric diagnosis to analytic derivation and honest discussion of parameter tradeoffs and recipe sensitivity.
- Value: ⭐⭐⭐⭐⭐ Drop-in replacement for standard Chinchilla fitting scripts, with L-shape profiling offering an immediate order-of-magnitude compute savings for pretraining labs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](../../ICLR2026/llm_pretraining/llm-jepa_large_language_models_meet_joint_embedding_predictive_architectures.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)
- [\[ICLR 2027\] Scaling Laws for Looped Mixture of Experts](scaling_laws_for_looped_mixture_of_experts.md)
- [\[ICLR 2027\] Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi.md)
- [\[ICLR 2027\] Small-Scale Experiments: Are We There Yet?](small-scale_experiments_are_we_there_yet.md)

</div>

<!-- RELATED:END -->
