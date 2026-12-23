---
title: >-
  [Paper Note] Whitening Improves Robustness to Spurious Correlations in Linear Probes
description: >-
  [ICLR 2027][Optimization & Theory][Linear Probes] Analyzes the covariance-spectrum simplicity bias of max-margin and L2-regularized linear probes and shows that nonlinear-shrinkage whitening removes it without group labels.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Linear Probes
  - Whitening
  - Spurious Correlations
  - Simplicity Bias
date: 2026-12-19
content_hash: eb8abf47a59f89b3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/) for clean math rendering, diagrams, and cross-venue search.

# Whitening Improves Robustness to Spurious Correlations in Linear Probes

**Conference**: ICLR 2027  
**arXiv**: [2609.39177](https://arxiv.org/abs/2609.39177)  
**OpenReview**: [https://openreview.net/forum?id=jyS8W0bWJR](https://openreview.net/forum?id=jyS8W0bWJR)  
**Area**: Optimization & Theory  
**Keywords**: Linear Probes, Whitening, Spurious Correlations, Simplicity Bias, Max-Margin Classifier  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/](https://en.papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/)  

## TL;DR
This paper proves that max-margin and $\ell_2$-regularized linear probes inherently favor directions associated with large eigenvalues of the representation covariance matrix, and demonstrates that preprocessing representations with Ledoit-Wolf nonlinear-shrinkage whitening removes this simplicity bias and substantially improves worst-group robustness without requiring group labels or prior knowledge of spurious correlations.

## Background & Motivation
Deep neural networks consistently exhibit a simplicity bias toward statistically easy-to-learn features, which frequently causes them to rely on spurious correlations such as image backgrounds, textures, or lexical shortcuts and suffer severe degradation on minority conflict groups. A prominent line of last-layer retraining work—exemplified by Deep Feature Reweighting (DFR) and Automatic Feature Reweighting (AFR)—has shown that pretrained or ERM-trained backbones already encode core features internally, so refitting only a linear probe on top of frozen representations can restore group robustness. Yet most existing last-layer methods still assume prior knowledge of the spurious attribute and require full or partial group annotations on a validation set for subsampling or reweighting, leaving truly annotation-free approaches relatively scarce.

In parallel, optimization theory establishes that $\ell_2$-regularized logistic regression on linearly separable data converges in direction to the max-margin classifier as the penalty vanishes (or under gradient descent), while spectral analyses commonly associate "simple" features with the top eigenvectors of the empirical representation covariance matrix. If the linear probe objective itself is geometrically biased toward high-variance eigendirections, then even when a backbone preserves clean core features, standard ERM probing will systematically exploit high-scale spurious features on majority groups and rely on noise coordinates to separate minority examples.

Rather than retraining the backbone or collecting auxiliary group labels, the authors target the representation geometry directly prior to fitting the probe. **Core idea: rewriting the max-margin and $\ell_2$-regularized logistic objectives in whitened coordinates reveals an inverse-eigenvalue weighting that drives simplicity bias, so equalizing covariance eigenvalues via nonlinear-shrinkage whitening eliminates this preference and boosts worst-group robustness with minimal overhead.**

## Method

### Overall Architecture
The method targets standard transfer and last-layer retraining settings in which an $\ell_2$-regularized logistic regression model (linear probe) is fitted on top of final-layer representations extracted from a pretrained or fine-tuned backbone. Given centered training embeddings and class labels, the pipeline inserts a single lightweight preprocessing stage before probe fitting: it estimates the representation covariance matrix on the training split using the analytical Ledoit-Wolf nonlinear shrinkage estimator, maps training, validation, and test representations into the whitened space via the inverse square root of that estimate, and then fits a class-balanced $\ell_2$-regularized logistic regression model (or feeds the whitened features directly into existing last-layer debiasing methods such as DFR, AFR, or NeuronTune). The backbone remains untouched, and no group labels or extra whitening hyperparameters are introduced.

### Key Designs

**1. Spectral simplicity bias of linear probes and whitening debiasing**

To formalize how strongly a linear classifier relies on high-variance "simple" features, the authors measure classifier simplicity using the Rayleigh quotient with respect to the empirical covariance matrix $\hat{\bm{\Sigma}} = \frac{1}{n-1}\sum_{i=1}^n \bm{x}_i \bm{x}_i^\top = \bm{U}\hat{\bm{\Lambda}}\bm{U}^\top$:

$$\mathrm{rq}(\bm{w}) := \frac{\bm{w}^\top \hat{\bm{\Sigma}} \bm{w}}{\bm{w}^\top \bm{w}} \in [0, \hat{\lambda}_1]$$

A larger Rayleigh quotient indicates stronger alignment with top covariance eigenvectors. Rewriting the inputs and classifier in whitened coordinates $\bm{z}_i := (\hat{\bm{\Lambda}}^\dagger)^{1/2}\bm{U}^\top \bm{x}_i$ and $\bm{v} := \hat{\bm{\Lambda}}^{1/2}\bm{U}^\top \bm{w}$ (where $\dagger$ is the Moore-Penrose pseudoinverse) preserves every signed margin $y_i \bm{w}^\top \bm{x}_i = y_i \bm{v}^\top \bm{z}_i$ on $\mathcal{S} = \operatorname{range}(\hat{\bm{\Sigma}})$, while transforming the squared $\ell_2$ norm into an inverse-eigenvalue weighted norm:

$$\|\bm{w}\|_2^2 = \bm{v}^\top \hat{\bm{\Lambda}}^\dagger \bm{v} = \sum_{k=1}^{r} \frac{v_k^2}{\hat{\lambda}_k}$$

This algebraic identity exposes the root cause of simplicity bias for both the max-margin limit ($\tau \to 0$) and fixed-penalty $\ell_2$-regularized logistic regression ($\tau > 0$): components aligned with large eigenvalues $\hat{\lambda}_k$ incur much smaller norm penalties than components along small-eigenvalue directions. Consequently, the probe favors high-variance features even when they yield inferior margins in whitened space. Whitening sets all nonzero eigenvalues to one, reducing the penalty to the isotropic norm $\|\bm{v}\|_2^2$ so that candidate separating hyperplanes are judged solely by their margins rather than feature scale.

**2. Geometric connections to standardization, uniform margins, and spectral decoupling**

The authors situate whitening relative to three closely related ideas to clarify why it works better than simpler scaling tricks. First, coordinate-wise standardization rescales each feature to unit variance but leaves inter-coordinate correlations intact, so the covariance spectrum remains uneven; moreover, standardization depends on the arbitrary coordinate basis, whereas whitening is affine-equivariant.

Second, whitened max-margin classification is mathematically equivalent to enforcing uniform margins. Writing the signed training margin as $m_i(\bm{w}) := y_i \bm{w}^\top \bm{x}_i$ and using $y_i^2 = 1$ with centered data gives $\bm{w}^\top \hat{\bm{\Sigma}} \bm{w} = \frac{1}{n-1}\sum_{i=1}^n m_i(\bm{w})^2$, so the whitened max-margin problem becomes:

$$\min_{\bm{w} \in \mathcal{S}} \frac{1}{n-1}\sum_{i=1}^{n} m_i(\bm{w})^2 \quad \text{s.t.} \quad m_i(\bm{w}) \ge 1,\ \forall i$$

This formulation explicitly penalizes margins that exceed the separation threshold, driving the classifier toward $m_i(\bm{w}) = 1$ across all points whenever feasible—a property previously shown to suppress shortcut reliance. Third, Appendix B proves that for centered data, Pezeshki et al.'s Spectral Decoupling (SD) with target-logit offset $\gamma_{y_i} = 0$ is exact-equivalent on linear models to fitting $\ell_2$-regularized logistic regression after whitening, achieving the same spectral debiasing without introducing an extra target-logit hyperparameter.

**3. High-dimensional robust whitening via nonlinear shrinkage**

Naive empirical whitening using $\hat{\bm{\Sigma}}^\dagger$ becomes numerically unstable when the representation dimension $p$ approaches or exceeds the sample size $n$. Near-singular covariance matrices produce tiny tail eigenvalues whose reciprocals explode, severely inflating uninformative noise directions that the probe can exploit to memorize training labels.

To prevent noise amplification, the paper replaces the empirical covariance matrix with the analytical nonlinear shrinkage estimator of Ledoit and Wolf (2020), which keeps the empirical eigenvectors $\bm{U}_r$ while adjusting each nonzero eigenvalue individually:

$$\hat{\bm{\Sigma}}_{\mathrm{LW}} = \bm{U}_r \operatorname{diag}\!\left(\frac{\hat{\lambda}_1}{\hat{\delta}_1}, \dots, \frac{\hat{\lambda}_r}{\hat{\delta}_r}\right) \bm{U}_r^\top$$

The adjustments $\hat{\delta}_i$ asymptotically minimize the Frobenius-norm estimation error relative to the population covariance as $n, p \to \infty$ with $p/n$ converging to a positive constant, requiring no tunable shrinkage hyperparameter. Whenever $p > n - 1$, the authors compute the shrinkage adjustments in the lower-dimensional $n \times n$ Gram matrix space and map them back to the nonzero eigenvalues of $\hat{\bm{\Sigma}}$, ensuring computational efficiency and stability even on small validation subsets.

**4. Asymptotic and underparameterized guarantees on a synthetic spurious DGP**

To verify the mechanism analytically, the authors study the standard synthetic spurious-correlation data-generating process (DGP) where $\bm{x} = (x_c, x_s, \bm{\epsilon}) \in \mathbb{R}^{q+2}$ combines a core feature $x_c \mid y \sim \mathcal{N}(y, \sigma^2)$, a scaled spurious feature $x_s = \gamma x_a$ (with attribute $a$ agreeing with $y$ with probability $\kappa_{\mathrm{tr}}$ and correlation $\rho_{\mathrm{tr}} = 2\kappa_{\mathrm{tr}} - 1$), and $q$ independent Gaussian noise coordinates $\bm{\epsilon} \sim \mathcal{N}(\bm{0}, \frac{\sigma_\epsilon^2}{q}\bm{I}_q)$. Under standard ERM, large $\gamma$ and sufficiently large $q$ cause the max-margin classifier to rely on $x_s$ for majority groups while memorizing minority groups through noise.

In the overparameterized asymptotic regime ($q, n \to \infty, q/n \to \psi > 1$), Theorem 1 derives closed-form probability limits for the empirically whitened max-margin classifier mapped back to original coordinates:

$$\hat{w}_{\mathrm{whiten}, c} \xrightarrow{p} \frac{\zeta - \rho_{\mathrm{tr}}^2}{\zeta^2 - \rho_{\mathrm{tr}}^2}, \qquad \hat{w}_{\mathrm{whiten}, s} \xrightarrow{p} \frac{\rho_{\mathrm{tr}} \sigma^2}{\gamma(\zeta^2 - \rho_{\mathrm{tr}}^2)}, \qquad \frac{1}{n}\|\hat{\bm{w}}_{\mathrm{whiten}, \epsilon}\|_2^2 \xrightarrow{p} \frac{\psi}{\sigma_\epsilon^2(\psi - 1)}\tau^2$$

where $\zeta := 1 + \sigma^2$ and $\tau^2 := \frac{\sigma^2(\zeta - \rho_{\mathrm{tr}}^2)}{\zeta^2 - \rho_{\mathrm{tr}}^2}$. This result shows that whitening completely eliminates sensitivity to the spurious scale $\gamma$—as $\gamma$ grows, the spurious coefficient shrinks proportionally as $1/\gamma$ so $\hat{w}_{\mathrm{whiten}, s} x_s$ stays invariant. Moreover, the factor $\frac{\psi}{\psi - 1}$ in the noise norm explains why unregularized empirical whitening blows up around the interpolation threshold $\psi \to 1$, directly motivating nonlinear shrinkage. In the underparameterized noiseless core/spurious case ($d = q + 2 < n, \sigma_y = \sigma_a = 0$), Proposition 1 combines uniform margins with Puli et al.'s Theorem 2 to prove that whitened max-margin recovers the exact core-only classifier $(1, 0, \bm{0})$ almost surely.

### Loss & Training
Preprocessing transforms are always fitted solely on the training representations (or the designated validation adaptation split for DFR, AFR, and NeuronTune) and applied unchanged to validation and test splits. Linear probes are fitted to convergence using scikit-learn's $\ell_2$-regularized logistic regression with an unpenalized intercept. For binary vision benchmarks, inverse-class-frequency weights $\omega_i = n / (2 n_{y_i})$ are applied to balance classes without group labels, while the nearly balanced three-class MultiNLI task uses unweighted multinomial logistic loss. The regularization parameter $\tau$ is tuned over a 24-point logarithmic grid $\{1, 5\} \times 10^k\ (k \in \{-5, \dots, 6\})$ by maximizing class-balanced validation accuracy $\operatorname{Acc}_{\mathrm{bal}}$ (breaking ties toward larger $\tau$), requiring zero group labels throughout.

## Key Experimental Results

### Main Results
The authors evaluate no preprocessing, standardization, and nonlinear-shrinkage whitening across three standard spurious-correlation benchmarks—Waterbirds (bird type vs. background), CelebA (blond hair vs. gender), and MultiNLI (entailment vs. negation words)—using fine-tuned ResNet-50 (10 seeds) for vision and BERT (5 seeds) for text. Because the paper presents main benchmark metrics via bar plots and 95% confidence-interval paired difference plots (Figures 3, 5, and 13), the table below summarizes the reported numerical gains and statistical significance outcomes faithfully:

| Benchmark & Backbone | Method | Whitening vs. None (Worst-Group Acc.) | Whitening vs. Standardization (Worst-Group Acc.) | Summary |
|---|---|---|---|---|
| Waterbirds (ResNet-50) | ERM linear probe | **+13.5 pp** (stat. significant) | **+23.6 pp** (stat. significant) | Equal-group accuracy also rises significantly; Rayleigh quotient drops sharply |
| CelebA (ResNet-50) | ERM linear probe | Stat. significant gain (Fig. 3) | Stat. significant gain (Fig. 3) | Significant improvements in both worst-group and equal-group accuracy |
| MultiNLI (BERT) | ERM linear probe | Not stat. significant | Not stat. significant | Rayleigh quotient drops, but negation cues are not purely high-eigenvalue shortcuts |
| Waterbirds (ResNet-50) | DFR / AFR / NT | Significant gain for DFR & AFR; NS for NT | Significant gain for DFR, AFR, and NT | DFR shows the largest Rayleigh quotient drop and largest worst-group gain |
| CelebA (ResNet-50) | DFR / AFR / NT | Not stat. significant | Not stat. significant | Baselines already have low simplicity; equal-group accuracy dips slightly for AFR (-0.8 / -0.6 pp) and NT (-0.8 pp vs. std.) |
| MultiNLI (BERT) | DFR / AFR / NT | NS for DFR/AFR; **-0.8 pp** for NT | NS for DFR/AFR; minor drop for NT | Only statistically significant worst-group degradation observed across all comparisons |

### Ablation Study
The paper further examines noise-to-sample ratio scaling ($q/n$), covariance estimation choices, and modern pretrained backbones (DINO ViT-B/16 and DeBERTa-v3-base across 3 seeds), corresponding to Figures 2, 10, 11, and 12:

| Analysis Axis | Comparison | Observed Outcome & Quantitative Evidence | Note |
|---|---|---|---|
| Synthetic DGP ($n=1000, \gamma=5, \kappa_{\mathrm{tr}}=0.9$) | Nonlinear-shrinkage whitening vs. ERM / standardization | Near-perfect OOD overall and worst-group accuracy for $q < n$; strong margin over ERM for $q \ge n$ | Matches Theorem 1 & Proposition 1 as ERM memorizes minority groups with noise when $q$ grows |
| Covariance estimator (Synthetic DGP) | Empirical whitening vs. nonlinear shrinkage | Empirical whitening collapses near $q/n = 1$; nonlinear shrinkage removes the drop | Directly confirms the $\frac{\psi}{\psi - 1}$ noise amplification spike at $\psi \to 1$ |
| Covariance estimator (Real benchmarks) | Nonlinear shrinkage vs. empirical whitening | Higher mean on Waterbirds & CelebA (not stat. significant); virtually identical on MultiNLI | MultiNLI has $n = 206{,}175 \gg p$, so $\hat{\bm{\Sigma}}^{-1} \approx \hat{\bm{\Sigma}}_{\mathrm{LW}}^{-1}$ |
| Modern backbones (3 seeds) | DINO ViT-B/16 (vision) / DeBERTa-v3-base (text) | Significant gains over both baselines on Waterbirds; beats none and matches standardization on CelebA; NS on MultiNLI | Confirms benefits extend beyond ResNet-50 while spectral structure varies by backbone |

### Key Findings
- **Magnitude of simplicity reduction predicts robustness gains**: Across all backbones, empirical covariance spectra are highly skewed, and unpreprocessed ERM probes exhibit high normalized Rayleigh quotients (Figures 4 and 6). Whitening delivers the biggest worst-group improvements precisely when the baseline probe has high simplicity (ERM on vision tasks and DFR on Waterbirds), whereas gains diminish once existing methods like DFR/AFR/NT have already lowered the Rayleigh quotient (e.g., on CelebA).
- **Why whitening outperforms standardization**: Standardization lowers the Rayleigh quotient only partially because cross-coordinate correlations keep eigenvalues uneven; this explains why whitening beats standardization by 23.6 pp on Waterbirds ERM.
- **Regularizing the covariance is critical near $q/n \approx 1$**: Naive empirical whitening inflates tiny noise eigenvalues when dimensionality rivals sample size, causing sharp OOD failure in synthetic tests. Ledoit-Wolf nonlinear shrinkage resolves this analytically with no tuning while converging smoothly to empirical whitening in large-$n$ regimes like MultiNLI.
- **Clear boundary of the simplicity-equals-spurious assumption**: On MultiNLI, whitening reduces the classifier's Rayleigh quotient just as expected yet yields no worst-group gain (and a -0.8 pp dip with NeuronTune), underscoring that negation words are semantically intertwined with entailment rather than purely high-variance spurious features.

## Highlights & Insights
- **Unified spectral lens across four debiasing concepts**: A single change of variables into whitened coordinates simultaneously explains the simplicity bias of max-margin and $\ell_2$-regularized probes while proving exact links to uniform margins and zero-offset Spectral Decoupling. This gives practitioners a clean geometric interpretation of previously separate regularizers.
- **Drop-in, label-free, and computationally light**: Unlike DFR or AFR, which require validation group annotations, or spectral-regularized pretraining methods that retrain the backbone, nonlinear-shrinkage whitening runs as an analytical preprocessing step on frozen embeddings and composes cleanly with existing last-layer debiasing pipelines.
- **Tight theory-to-practice loop**: The Rayleigh quotient provides a measurable empirical diagnostic for simplicity bias, and the $\frac{\psi}{\psi - 1}$ singularity in Theorem 1 directly explains the empirical whitening collapse at $q/n = 1$, making Ledoit-Wolf shrinkage a principled necessity rather than an ad hoc tweak.
- **Actionable takeaway for transfer learning**: When fitting linear probes on frozen foundation-model features under potential subpopulation shifts, checking the covariance spectrum and substituting nonlinear-shrinkage whitening for standard feature scaling is an inexpensive default worth testing.

## Limitations & Future Work
- **Reliance on the assumption that high-eigenvalue features are spurious**: As the authors acknowledge, whitening implicitly treats top covariance directions as shortcuts; whenever large-eigenvalue components carry essential core semantics (as partially seen on MultiNLI), flattening the spectrum may bring no benefit or slightly hurt performance.
- **Cannot mitigate non-spectral sources of spurious correlations**: Whitening targets only eigenvalue-induced simplicity bias and does not resolve other shortcut mechanisms such as geometric skew from group imbalance or non-linearly entangled spurious cues.
- **Scope restricted to linear probes and three classic benchmarks**: Both the theoretical proofs and experiments focus on linear heads over Waterbirds, CelebA, and MultiNLI (and main results are plotted rather than tabulated in absolute numbers), leaving extensions to nonlinear classifiers and broader real-world distribution shifts open.
- **Optimal representation geometry beyond full whitening**: Since full isotropic whitening is not universally optimal, exploring partial or power-law whitening $\hat{\bm{\Sigma}}^{-\alpha}$ ($\alpha \in [0, 1/2]$) or task-adaptive spectral shaping is a promising follow-up direction.

## Related Work & Insights
- **vs Deep Feature Reweighting (DFR, Kirichenko et al., 2023) & Automatic Feature Reweighting (AFR, Qiu et al., 2023)**: Both methods mitigate spurious correlations by retraining the last linear layer, but DFR requires full validation group labels for balanced subsampling and AFR still uses partial validation group labels for model selection. Whitening requires no group labels at all, substantially improves standalone ERM probes, and further boosts DFR and AFR on Waterbirds when combined.
- **vs Spectral Decoupling (SD, Pezeshki et al., 2021) & Spectral-Regularized Contrastive Learning (Ghanooni et al., 2025)**: SD adds a squared-logit penalty to counter gradient starvation, and Ghanooni et al. train semi-supervised networks to enforce uniform representation eigenvalues. This paper shows that on centered linear probes, whitening is equivalent to SD without the target-logit hyperparameter and achieves eigenvalue uniformity post hoc without expensive backbone retraining.
- **vs Wadia et al. (2021)**: Wadia et al. argued that whitening can harm generalization by discarding useful second-moment information. This work presents the complementary OOD perspective: under spurious correlations, those very second moments steer linear probes toward high-variance shortcuts, so removing them via whitening improves worst-group robustness.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies max-margin simplicity bias, uniform margins, and spectral decoupling via whitened coordinates; while whitening itself is classical, the theoretical framing and application to group-robust linear probing are sharp.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic asymptotic verification, three standard benchmarks, modern vision/text backbones, and integration with three strong last-layer baselines, though benchmark diversity is modest and main plots omit exact absolute tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and transparent, progressing smoothly from algebraic intuition to high-dimensional theory and honest discussion of failure cases like MultiNLI.
- Value: ⭐⭐⭐⭐☆ Delivers a zero-label, low-cost, theoretically grounded preprocessing baseline that practitioners can immediately adopt when evaluating or debiasing linear probes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2027\] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets](lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets.md)
- [\[NeurIPS 2025\] OrthoGrad Improves Neural Calibration](../../NeurIPS2025/optimization/orthograd_improves_neural_calibration.md)
- [\[ICML 2025\] Generalization and Robustness of the Tilted Empirical Risk](../../ICML2025/optimization/generalization_and_robustness_of_the_tilted_empirical_risk.md)

</div>

<!-- RELATED:END -->
