---
title: >-
  [Paper Note] When do data mixtures improve scaling laws? Insights from high-dimensional regression.
description: >-
  [ICLR 2027][Learning Theory][Data Mixtures] Characterizes minimax and ridge regression scaling laws under heterogeneous high-dimensional data mixtures, identifying exact spectral and sample-growth regimes where mixing strictly improves the scaling exponent.
tags:
  - ICLR 2027
  - Learning Theory
  - Data Mixtures
  - Scaling Laws
  - Ridge Regression
date: 2026-12-19
content_hash: 301ba131497ed699
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/) for clean math rendering, diagrams, and cross-venue search.

# When do data mixtures improve scaling laws? Insights from high-dimensional regression.

**Conference**: ICLR 2027  
**arXiv**: [2609.38011](https://arxiv.org/abs/2609.38011)  
**OpenReview**: [https://openreview.net/forum?id=B7gpcboEWu](https://openreview.net/forum?id=B7gpcboEWu)  
**Area**: Learning Theory  
**Keywords**: data mixtures, scaling laws, high-dimensional ridge regression, minimax risk, deterministic equivalent  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/](https://en.papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/)  

## TL;DR
This paper establishes minimax risk bounds and deterministic equivalents for mixed ridge regression under heterogeneous high-dimensional covariances, proving that an auxiliary domain strictly accelerates the scaling exponent over either dataset alone if and only if its spectrum is sufficiently heavier-tailed ($\delta > 1$) and its sample growth lies in an intermediate window ($\gamma_{\rm c} < \gamma_2 < 1$), with qualitatively matching evidence from 81.5M language model pretraining.

## Background & Motivation
Modern machine learning systems, especially large language models, are trained on mixtures of heterogeneous domains, making dataset composition a central lever for downstream performance. Empirical work has proposed a wide range of mixture-selection strategies—such as transferring weights from small proxy models (DoReMi, DoGE), extrapolating optimal mixtures across compute budgets (AutoScale), and adapting domain weights online (Skill-It, Aioli, ADO)—while empirical mixing laws suggest that mixture proportions can alter scaling exponents yet remain fragile to training hyperparameters. Despite this activity, the field still lacks a principled criterion to separate cases where auxiliary data merely adds more samples (improving only the constant prefactor) from cases where mixing genuinely improves the scaling law exponent.

Theoretical analyses have not yet closed this gap. Scaling laws for single-distribution linear regression, kernel regression, and simplified neural models are well understood, but multi-source analyses remain limited: earlier models often predict that mixture weights affect only prefactors, while studies of real-plus-surrogate data or mismatched labeling objectives do not identify when combining datasets beats both individual sources in high-dimensional regression. Although faster minimax rates from data mixing have recently been shown for nonparametric Hölder classes, how decaying feature spectra and unequal sample growth rates interact in high-dimensional regression remains open.

This paper uses a tractable high-dimensional linear/kernel regression model with a shared regression function, heterogeneous feature covariances and noise levels, and domains whose sample sizes grow at different rates. **Core idea: characterize the statistical limit via a variational minimax risk for general covariances and derive deterministic equivalents for mixed ridge regression under commutative covariances, then specialize both to aligned power-law spectra to map out the exact phase diagram in spectral tail difference $\delta$ and auxiliary growth rate $\gamma_2$ where data mixing strictly improves the scaling exponent—and validate this phase behavior on language model pretraining.**

## Method

### Overall Architecture
The paper builds its theoretical and empirical argument in four stages. It first formulates a $K$-domain high-dimensional regression model sharing a target vector $\theta_*$ with domain-specific covariances $C_i$, noise variances $\sigma_{\varepsilon_i}^2$, and sample sizes $n_i$ (covering both kernel ridge regression and importance-weighted objectives). Next, it proves a variational minimax risk characterization under an ellipsoidal constraint for general covariances (Theorem 1) and derives deterministic equivalents for the bias and variance of mixed ridge regression under commutative covariances (Theorem 2). Specializing to two domains with aligned power-law spectra yields explicit minimax rates (Theorem 3), optimal ridge rates (Theorem 4), and exact conditions for ridge minimax optimality and saturation (Corollary 1). Finally, the authors validate the predicted regimes on synthetic power-law regression, real image features (CIFAR-10 and ImageNet-100), and an 81.5M-parameter GPT-2-style language model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Domain High-Dim Regression<br/>shared θ*, heterogeneous C_i / σ_i / n_i"] --> B["Variational Minimax Characterization<br/>Theorem 1: Gaussian sequence equivalence"]
    A --> C["Mixed Ridge Deterministic Equivalent<br/>Theorem 2: coupled fixed point & bias-variance"]
    B --> D["Two-Domain Power-Law Scaling Laws<br/>Theorems 3 & 4: (δ, γ_2) phase diagram"]
    C --> D
    D --> E["Ridge Minimax Optimality & Saturation<br/>Corollary 1: strict gain for δ>1, γ_c<γ_2<1"]
    E --> F["Empirical Validation<br/>synthetic / real image features / 81.5M LM"]
```

### Key Designs

**1. Variational Minimax Characterization: Reducing multi-domain regression to a Gaussian sequence model**

To determine when data mixtures improve the fundamental statistical rate regardless of the estimator, the authors analyze the minimax excess test risk over an ellipsoid $\Theta = \{\theta : \|S^{1/2}\theta\|_2 \le R\}$ under a design-concentration condition (Assumption 1, covering independent sub-Gaussian coordinates and convex Lipschitz concentration). Theorem 1 shows that, up to constants depending on the maximum class signal-to-noise ratio $E_0 = R^2 \max_i \|H_i\|_{\mathrm{op}}/\sigma_{\varepsilon_i}^2$, the minimax risk matches that of a single Gaussian sequence model governed by an additive information operator $M$:

$$M = \sum_{i=1}^{K} \frac{n_i}{\sigma_{\varepsilon_i}^2} S^{-1/2} C_i S^{-1/2}, \qquad \frac{1}{\pi^2}\mathcal{L}(M) \le \mathrm{R}_*(n_1,\dots,n_K) \le (1 + C E_0)\mathcal{L}(M)$$

Here each domain $i$ contributes information proportional to $n_i / \sigma_{\varepsilon_i}^2$ weighted by its constraint-rescaled covariance $H_i$. When $S$ and the $C_i$ commute, the variational functional reduces to a scalar truncation tradeoff in the shared eigenbasis: each estimated coordinate incurs variance proportional to its test weight divided by the total information across domains, while unestimated coordinates contribute truncation bias. The lower bound follows from a van Trees-type inequality, and the upper bound is attained by an explicit linear estimator whose random-design variance is controlled via concentration.

**2. Mixed Ridge Deterministic Equivalent: Capturing practical test error via a coupled fixed-point system**

Because the minimax-achieving linear estimator requires knowing the population covariances, the paper next analyzes the practical mixed ridge estimator $\hat{\theta} = (\sum_i X_i^\top X_i + \lambda I)^{-1} \sum_i X_i^\top y_i$ (which also covers domain-reweighted objectives $\sum_i a_i \|X_i\theta - y_i\|_2^2$ via the rescaling $(C_i, \sigma_{\varepsilon_i}^2, \pi_k^*) \to (a_i C_i, a_i \sigma_{\varepsilon_i}^2, \pi_k^*/a_k)$). Assuming pairwise commutative covariances and a polynomial lower bound on the regularized spectrum (Assumption 2), Theorem 2 uses leave-one-out arguments on coupled resolvent traces to show that the conditional test risk concentrates around a population-only deterministic equivalent $\overline{\mathsf{R}} = \sum_k \pi_k^*(\overline{\mathsf{B}}_k + \overline{\mathsf{V}}_k)$ driven by effective sample sizes $\mu_i$:

$$\mu_i = \frac{n_i}{1 + \mathrm{Tr}(C_i \overline{G})}, \qquad \overline{G} = \left(\sum_{i=1}^{K} \mu_i C_i + \lambda I\right)^{-1}$$

Each dataset's nominal sample size $n_i$ is deflated by the effective dimension $\mathrm{Tr}(C_i \overline{G})$ it must fit, yielding an effective sample size $\mu_i \le n_i$. Lemma 1 further proves that under power-law spectra and optimal regularization $\lambda_*$, the additive approximation error in Theorem 2 is $o(\overline{\mathsf{R}}_1^*)$, ensuring that scaling exponents derived from the deterministic equivalent match the true excess risk of mixed ridge regression.

**3. Two-Domain Power-Law Scaling Laws: Pinpointing the exact phase diagram for strict scaling gains**

Specializing to $K=2$ with target test distribution $\pi^* = e_1$, aligned diagonal spectra $[C_1]_{kk} = k^{-\alpha_1}$ and $[C_2]_{kk} = k^{-\alpha_2}$ ($\alpha_1, \alpha_2 > 1$), sample sizes $n_1 = n$ and $n_2 = \lfloor n^{\gamma_2} \rfloor$, spectral tail gap $\delta = \alpha_1 - \alpha_2$, and target regularity $s$ (so $[C_1^{1/2}\theta_*]_k \asymp k^{-(1+2s)/2}$), the single-dataset minimax exponents are $\Gamma_{\rm tar} = \frac{2s}{1+2s}$ and $\Gamma_{\rm aux} = \frac{2s\gamma_2}{1+2s-\delta}$ ($\delta < 1$) or $\gamma_2$ ($\delta \ge 1$), with critical growth threshold $\gamma_{\rm c} = 1 - \frac{\delta}{1+2s}$.

Theorem 3 reveals a clean frequency division around the crossover index $j_{\rm c} = (n/n_2)^{1/\delta} = n^{(1-\gamma_2)/\delta}$ where the combined per-coordinate information $I_j \asymp n + n_2 j^\delta$ transitions from target-dominated ($j < j_{\rm c}$) to auxiliary-dominated ($j > j_{\rm c}$). Mixing strictly improves the minimax rate over both individual domains—achieving $n^{-(\delta - 1 + \gamma_2)/\delta}$—if and only if **$\delta > 1$** (the auxiliary tail is heavy enough that the post-crossover variance $\sum_{j>j_{\rm c}} (n_2 j^\delta)^{-1} \asymp j_{\rm c}/n$ is summable, so learning all higher frequencies costs no more than learning the first $j_{\rm c}$) and **$\gamma_{\rm c} < \gamma_2 < 1$** (auxiliary data is large enough to beat the target-only cutoff $j_{\rm c} < m_{\rm tar}$ while remaining smaller than the target dataset so target samples still anchor low frequencies). Otherwise, the mixed rate collapses to target-only ($\gamma_2 \le \gamma_{\rm c}$) or auxiliary-only ($\delta \le 1$ or $\gamma_2 \ge 1$).

**4. Ridge Minimax Optimality & Saturation: Overcoming Tikhonov saturation with heavy-tailed auxiliary data**

Theorem 4 derives the optimal-regularization ridge exponent $\Gamma$, where classical Tikhonov saturation appears through truncated regularities $a = \min\{s, \alpha_1\}$ and $b = \min\{s, \alpha_2\}$ and a shifted threshold $\gamma_{\rm c}^{\rm ridge} = 1 - \frac{\delta}{1 + 2\max\{a,b\}}$. Comparing Theorems 3 and 4 yields Corollary 1: mixed ridge regression achieves the mixed minimax rate if and only if either (i) $\gamma_2 \le \gamma_{\rm c}$ and $s \le \alpha_1$, or (ii) $\gamma_2 \ge \gamma_{\rm c}$ and either $s \le \alpha_2$ or $\delta \ge 1$.

Crucially, throughout the entire strict-improvement regime ($\delta > 1$ and $\gamma_{\rm c} < \gamma_2 < 1$), ridge regression is minimax optimal for *every* regularity $s$—including $s > \alpha_1$, where target-only ridge is suboptimal due to saturation. Thus, a sublinear amount of heavier-tailed auxiliary data ($n_2 = o(n)$) simultaneously cures ridge saturation and delivers a strictly faster scaling exponent. By contrast, when $0 < \delta < 1$ and $\alpha_2 < s \le \alpha_1$, the authors identify "mixing-induced saturation": ridge is minimax optimal on target data alone, yet once auxiliary data improves its exponent above $\gamma_{\rm c}$, it falls short of the mixed minimax rate.

## Key Experimental Results

### Main Results
The paper evaluates its theory across three settings: (1) synthetic power-law Gaussian regression ($\alpha_1=3.2, \alpha_2=1.2, \beta=0.6, d=512$, giving $\delta=2.0 > 1$); (2) mixed ridge regression on real image embeddings (CLIP ViT-B/32 on CIFAR-10 and ResNet-18 on ImageNet-100, violating commutativity); and (3) from-scratch pretraining of an 81.5M-parameter GPT-2-style transformer (6 layers, width 768, 12 heads, context length 512) on SlimPajama, using StackExchange as the target domain ($n \in \{4,6,8,12,16,20\}$M tokens) and $n_2 = 4(n/4\text{M})^{\gamma_2}$ tokens from a six-domain OOD auxiliary mixture. The table summarizes the observed regimes across Figures 1–3:

| Setting | Config / Regime | Single-Domain Baseline | Mixture Behavior & Theory Match |
|---|---|---|---|
| Synthetic power-law ($\delta=2.0$) | $\gamma_2 = 0.78 \in (\gamma_{\rm c}, 1)$ | Slower target-only & aux-only rates | Empirical risk tracks Theorem 2 tightly; optimal ridge hits mixed minimax rate and beats both single domains |
| Synthetic power-law ($\delta=2.0$) | $\gamma_2 = 1.1 \ge 1$ | Auxiliary-only dominates | Mixed ridge collapses to auxiliary-only rate; no extra scaling gain |
| Synthetic power-law ($\delta=2.0$) | $\gamma_2 = 0.35 \le \gamma_{\rm c}$ | Target-only dominates | Mixed ridge collapses to target-only rate; auxiliary data does not improve exponent |
| CIFAR-10 / ImageNet-100 features | Class splits (0–4 vs 5–9; 0–49 vs 50–99) | Non-commutative real covariances | Empirical test errors closely match Theorem 2 deterministic equivalents despite assumption violations |
| 81.5M GPT-2 (6-domain OOD aux) | $\gamma_2 = 1.25$ vs $0.75, 1.75$ | Target/aux single-domain NLL curves | Mixture lowers target NLL noticeably faster than both single domains at $\gamma_2=1.25$; gain vanishes at $0.75$ and $1.75$ |

### Ablation Study
To test whether spectral separation ($\delta > 1$) is necessary, Appendix G.2 constructs a distributionally close auxiliary dataset (90% independent StackExchange + 10% six-domain OOD mixture) and fits linear OLS slopes $\text{NLL} = \alpha + s \ln(n)$ over $n \in \{4,6,8,12,16,20\}$M target tokens averaged over 3 seeds (more-negative values indicate faster loss reduction):

| $\gamma_2$ | Target-only Slope | Auxiliary-only Slope | Mixture Slope | Improvement vs Target | Improvement vs Auxiliary |
|---|---|---|---|---|---|
| 0.75 | -0.8319 | -0.6085 | -0.8742 | +5.1% | +43.7% |
| 1.00 | -0.8319 | -0.8389 | -1.0272 | +23.5% | +22.4% |
| 1.25 | -0.8319 | -1.1155 | -1.1225 | +34.9% | +0.6% |
| 1.50 | -0.8319 | -1.4015 | -1.2513 | +50.4% | -10.7% |
| 1.75 | -0.8319 | -1.5971 | -1.3208 | +58.8% | -17.3% |
| 2.00 | -0.8319 | -1.7332 | -1.4361 | +72.6% | -17.1% |

### Key Findings
- **The intermediate growth-rate window carries over to LM pretraining**: On the six-domain OOD auxiliary set (dominated by GitHub at 0.637), the token-frequency plot (Figure 3d) shows that auxiliary data places higher mass on tokens rare in StackExchange—a token-level analogue of heavier-tailed auxiliary covariance. Only at the intermediate growth rate $\gamma_2 = 1.25$ does the mixture visibly beat both single-domain curves; both $\gamma_2 = 0.75$ and $\gamma_2 = 1.75$ lose this advantage.
- **Close distributions fail to sustain dual-domain gains**: In the close-distribution ablation (Table 1), for $\gamma_2 \ge 1.25$ the mixture slope yields negligible gain ($+0.6\%$) or substantial degradation ($-10.7\%$ to $-17.3\%$) relative to auxiliary-only training, qualitatively confirming that spectral separation is required for genuine scaling-law improvement.
- **Deterministic equivalents remain accurate beyond commutativity**: Even on real CLIP ViT-B/32 and ResNet-18 embeddings whose domain covariances do not commute, the Theorem 2 predictions track empirical test risk closely, supporting the conjecture that commutativity is mainly a proof artifact.

## Highlights & Insights
- **Frequency-division intuition via the crossover $j_{\rm c}$**: The paper turns abstract multi-domain risk bounds into a transparent mechanism—target data anchors low-frequency modes while heavier-tailed auxiliary data covers high-frequency modes at negligible extra variance once $\delta > 1$. This gives a clean theoretical lens on why diverse corpora (such as code mixed with QA text) can accelerate target-domain scaling.
- **Sublinear auxiliary data cures ridge saturation**: Even when target-only ridge regression is crippled by Tikhonov saturation ($s > \alpha_1$), adding only $n_2 = o(n)$ heavy-tailed auxiliary samples restores minimax optimality and strictly improves the exponent. This shows that data mixtures alter effective spectral geometry rather than merely inflating sample count.
- **Thoughtful bridge from linear theory to transformers**: Linking covariance tail decay to target-sorted token frequency distributions and running a matched OOD vs. 90%-similar ablation makes the theoretical phase diagram directly testable in autoregressive pretraining.

## Limitations & Future Work
- **Shared noiseless target function**: The theory assumes all domains share the exact same ground-truth $\theta_*$ (pure covariate and noise shift, no concept or label shift). In real LLM pretraining, domain conflicts and differing conditional distributions can cause negative transfer not captured here.
- **Technical proof assumptions and fixed linear features**: Theorem 2 requires pairwise commuting covariances and yields an additive error bound (with multiplicative bounds left open); moreover, the fixed-feature linear setup does not model representation learning or joint compute-optimal scaling of model size and data mixture.
- **Small-scale LM validation and missing OOD slope table**: Language model runs are limited to a single 81.5M-parameter model over 4–20M target tokens, and the paper reports OLS slope tables only for the close-distribution ablation (Table 1) rather than the main OOD mixture (Figure 3). In Table 1, $\gamma_2=1.0$ still shows a $+23.5\%/+22.4\%$ slope gain in the finite-token regime, leaving open how finite-horizon effects shift the empirical window at larger scales.

## Related Work & Insights
- **vs Empirical Mixing Laws (DoReMi, DoGE, RegMix, AutoScale)**: Prior empirical methods fit parametric mixing curves or transfer weights from proxy models without explaining when auxiliary data changes the scaling exponent itself; this paper supplies exact minimax and ridge conditions separating exponent gains from prefactor gains.
- **vs Linear Data-Mixture Theory (Dai & Zheng 2026; Jain et al. 2024)**: Earlier linear analyses model learning curves under mixed or surrogate data but do not establish strict scaling-exponent improvements over both single domains; by allowing heterogeneous power-law spectra and unequal growth rates $\gamma_2$, this work pinpoints the exact strict-gain regime.
- **vs Mismatched-Objective Scaling (Jagadeesan et al. 2025)**: While that work shows mixing data labeled by different objectives can worsen ridge scaling at large sample sizes, this paper isolates shared-target covariate heterogeneity, complementing it to clarify when mixing helps versus hurts.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First exact minimax and ridge phase diagram showing when high-dimensional data mixtures strictly improve scaling exponents, plus a sharp saturation-breaking result.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans synthetic power-law regression, real vision embeddings, and 81.5M GPT-2 pretraining with a close-distribution ablation, though LM scale is small and OOD slopes are not tabulated.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, well-structured, and lucid in translating theorem conditions into intuitive spectral and token-frequency mechanisms.
- Value: ⭐⭐⭐⭐☆ Provides a solid theoretical foundation and actionable spectral/growth-rate intuition for multi-domain pretraining and positive distribution shift.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks](how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network.md)
- [\[ICLR 2027\] Learnability and Competition in High-Dimensional Multi-Component ICA](learnability_and_competition_in_high-dimensional_multi-component_ica.md)
- [\[ICLR 2027\] Weighting Schedules Govern What and When Score-Based Generative Models Learn from Multimodal Data](weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro.md)
- [\[ICLR 2026\] High-dimensional Analysis of Synthetic Data Selection](../../ICLR2026/learning_theory/high-dimensional_analysis_of_synthetic_data_selection.md)
- [\[ICLR 2026\] Learning under Quantization for High-Dimensional Linear Regression](../../ICLR2026/learning_theory/learning_under_quantization_for_high-dimensional_linear_regression.md)

</div>

<!-- RELATED:END -->
