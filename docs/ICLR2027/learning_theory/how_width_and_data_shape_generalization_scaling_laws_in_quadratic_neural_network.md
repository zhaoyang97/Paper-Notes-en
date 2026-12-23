---
title: >-
  [Paper Note] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks
description: >-
  [ICLR 2027][Optimization & Theory][Scaling Laws] Maps finite-width quadratic neural network ERM to rank-constrained matrix sensing and uses non-asymptotic AMP state evolution to derive the joint width-data-regularization phase diagram, proving optimal width and post-training pruning match Bayes-optimal scaling rates.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Scaling Laws
  - Quadratic Neural Networks
  - Feature Learning
  - Implicit Regularization
date: 2026-12-19
content_hash: f28a0eaf58fe1da6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/) for clean math rendering, diagrams, and cross-venue search.

# How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks

**Conference**: ICLR 2027  
**arXiv**: [2606.28242](https://arxiv.org/abs/2606.28242)  
**OpenReview**: [https://openreview.net/forum?id=BspLB4V0W5](https://openreview.net/forum?id=BspLB4V0W5)  
**Code**: [https://github.com/SPOC-group/WidthQuadraticNetworks](https://github.com/SPOC-group/WidthQuadraticNetworks)  
**Area**: Learning Theory  
**Keywords**: Scaling Laws, Quadratic Neural Networks, Feature Learning, Implicit Regularization, Approximate Message Passing  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/](https://en.papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/)  

## TL;DR
This paper maps $\ell_2$-regularized empirical risk minimization (ERM) in finite-width two-layer quadratic neural networks to rank-constrained positive semidefinite matrix sensing and derives a complete joint width-data-regularization phase diagram via non-asymptotic Approximate Message Passing (AMP) state evolution, showing that finite width acts as an implicit regularizer capable of achieving Bayes-optimal scaling rates on par with optimal weight decay and post-training pruning.

## Background & Motivation
Scaling laws have become a central framework for relating machine learning performance to data size, model size, and compute. However, most theoretical analyses of model-size scaling laws assume fixed representations, such as kernel regression or random feature models, where adding parameters does not alter learned features and thus misses how width shapes feature learning. Meanwhile, recent theoretical studies of width scaling in feature-learning regimes focus on idealized continuous-time population dynamics or online SGD limits controlled by training time, leaving open how test error, training error, and interpolation behave jointly with sample size and parameter count under finite-sample ERM.

The core tension is that in a genuine feature-learning model, finite width simultaneously restricts representational capacity and makes the optimization landscape non-convex, preventing convex full-rank theories (such as $p \ge d$ quadratic networks) from transferring directly. When learning high-dimensional targets with power-law decaying spectra from finite noisy data, the predictor faces an intricate trade-off between recovering leading signal directions and overfitting noise-dominated bulk directions, giving rise to double descent and interpolation peaks. Without an analytical framework that unifies width $p$, sample size $n$, weight decay $\lambda$, and target spectral decay $\gamma$, one cannot tell whether width acts merely as a capacity knob or fundamentally reshapes the learned feature spectrum like explicit regularization.

To isolate these mechanisms in a tractable feature-learning setting, the authors study centered quadratic two-layer neural networks trained on Gaussian inputs with a power-law spectral target, where finite-width ERM maps exactly to rank-constrained, nuclear-norm-regularized matrix sensing. **Core idea: leverage the rank constraint induced by finite width together with non-asymptotic AMP state evolution to characterize the learned quadratic feature matrix as a spectrally thresholded and rank-$p$ truncated noisy target, yielding explicit joint scaling phase diagrams and proving that optimal finite width serves as an implicit regularizer achieving Bayes-optimal rates.**

## Method

### Overall Architecture
The paper studies $\ell_2$-regularized ERM in the high-dimensional scaling limit $d \gg 1$ with hidden width $p = \Theta(d^\rho)$, sample size $n = \Theta(d^\alpha)$, and effective regularization $\tilde{\lambda} = \lambda\sqrt{p/d} = \Theta(d^\ell)$. Inputs are i.i.d. standard Gaussian vectors, and labels are generated by a symmetric quadratic target matrix with power-law eigenvalues $\{\sqrt{d}i^{-\gamma}/\sqrt{\zeta(2\gamma)}\}_{i=1}^d$ ($\gamma > 1/2$) plus Gaussian label noise of variance $\Delta \ge 0$. The analytical pipeline proceeds in four sequential stages: reformulating the quadratic network as rank-constrained PSD matrix sensing, deriving non-asymptotic AMP state evolution equations via Gaussian universality, performing BBP spike-plus-semicircle asymptotic analysis to map out under-regularized and over-regularized phase diagrams, and comparing the optimal scaling rates achieved by weight decay, width selection, and post-training spectral pruning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["High-Dimensional Gaussian Data & Power-Law Target<br/>n=Θ(d^α), p=Θ(d^ρ), γ>1/2"] --> B["Rank-Constrained Matrix Sensing Reformulation<br/>S=W^T W/√(pd), rk(S)≤p"]
    B --> C["Non-Asymptotic AMP State Evolution<br/>Spectral Truncation Denoiser & (δ, ε) Equations"]
    C --> D["BBP Spike + Semicircle Asymptotic Analysis<br/>Under-Regularized, Over-Regularized & Rank Collapse"]
    D -->|ℓ < α/2-1| E["Under-Regularized Four-Phase Diagram<br/>Low-Width → Overfitting → Post-Interp. Decay → Plateau"]
    D -->|α/2-1 < ℓ < α-3/2| F["Over-Regularized Two-Phase Diagram<br/>Low-Width Decay → Full-Width Plateau"]
    E --> G["Comparison of Three Optimal Regularization Routes<br/>Optimal λ / Optimal Width / Post-Training Pruning"]
    F --> G
```

### Key Designs

**1. Rank-Constrained Matrix Sensing Reformulation: turning network width into an explicit spectral rank bound**

Analyzing global minimizers directly in the weight space of a two-layer network is intractable, but the centered quadratic activation $\sigma_j(z) = z^2 - \|\boldsymbol{w}_j\|_2^2/d$ allows rewriting the predictor as a linear inner product in matrix space, $f(\boldsymbol{x}_\mu; \boldsymbol{W}) = \operatorname{Tr}[\boldsymbol{S}\boldsymbol{G}_\mu]$, with $\boldsymbol{S} = \boldsymbol{W}^\top\boldsymbol{W}/\sqrt{pd} \in \mathbb{R}^{d\times d}$ and $\boldsymbol{G}_\mu = (\boldsymbol{x}_\mu\boldsymbol{x}_\mu^\top - \boldsymbol{I}_d)/\sqrt{d}$. As the first-layer weights range over $\mathbb{R}^{p\times d}$, $\boldsymbol{S}$ spans the cone of positive semidefinite matrices of rank at most $p$, while weight decay $\lambda\|\boldsymbol{W}\|_F^2$ becomes trace (nuclear norm) regularization $d\tilde{\lambda}\operatorname{Tr}(\boldsymbol{S})$.

$$
\boldsymbol{\hat{S}} = \arg\min_{\boldsymbol{S}\succeq 0,\,\mathrm{rk}(\boldsymbol{S})\le p}\left\{\sum_{\mu=1}^{n}\left(y_\mu - \operatorname{Tr}[\boldsymbol{S}\boldsymbol{G}_\mu]\right)^2 + d\tilde{\lambda}\operatorname{Tr}(\boldsymbol{S})\right\}, \quad \tilde{\lambda} = \lambda\sqrt{\frac{p}{d}}
$$

This equivalence cleanly disentangles two mechanisms: explicit weight decay induces spectral sparsity via nuclear norm shrinkage, whereas finite width $p < d$ imposes a non-convex rank constraint that restricts the learner to at most $p$ spectral directions. Unlike full-width ($p \ge d$) convex formulations, this rank-$p$ cutoff is precisely what turns width into an implicit regularizer.

**2. Non-Asymptotic AMP State Evolution: reducing finite-width ERM to coupled scalar equations**

To quantitatively predict the excess test error $\mathcal{E}(\boldsymbol{\hat{W}})$ and training loss under the non-convex rank constraint, the authors apply Gaussian universality (replacing $\boldsymbol{G}_\mu$ with $\text{GOE}(d)$ matrices) within the replica-symmetric AMP state evolution framework for non-separable regularizers. The key technical step solves the rank-constrained PSD matrix denoiser in closed form: by Von Neumann's trace inequality, the optimal denoised matrix shares eigenvectors with its noisy input and applies a shifted ReLU shrinkage to only the top $p$ sorted eigenvalues while zeroing out the remaining $d - p$ eigenvalues.

This yields Result 1: for $n, p, d \gg 1$, the learned matrix is distributed as a rank-$p$ PSD projection of the target corrupted by GOE noise of scale $\delta$ and shifted by $\tilde{\lambda}\epsilon$, while the excess test error is determined solely by the scalar parameters $(\delta, \epsilon)$:

$$
\boldsymbol{\hat{S}} \overset{d}{\sim} (\boldsymbol{S}_\star + \delta\boldsymbol{Z} - \tilde{\lambda}\epsilon\boldsymbol{I}_d)_{(p)}^{+}, \qquad \mathcal{E}(\boldsymbol{\hat{W}}) \sim \frac{2n}{d^2}\delta^2 - \frac{\Delta}{2}
$$

Here $(\delta, \epsilon)$ solve a coupled two-equation fixed-point system (Eq. 9) expressed via the second spectral moment $J_p(\delta, \tilde{\lambda}\epsilon) = \frac{1}{d}\operatorname{Tr}(\boldsymbol{\hat{S}}_{\delta,\tilde{\lambda}\epsilon}^2)$ and its partial derivatives. Extending these equations heuristically from the canonical $n = \Theta(d^2)$ asymptotic limit to general polynomial scalings provides an accurate non-asymptotic predictor across all regimes.

**3. BBP Spike + Semicircle Asymptotic Analysis: deriving the full under- and over-regularized phase diagrams**

To extract closed-form scaling exponents $\beta$ (where $\mathcal{E} = \Theta(d^\beta)$), the authors model the spectrum of $\boldsymbol{S}_\star + \delta\boldsymbol{Z}$ using BBP phase transition theory as a Wigner semicircular bulk of radius $2\delta$ plus $K$ outlying signal spikes satisfying $\sqrt{d}K^{-\gamma} \ge \delta$. By systematically analyzing whether the rank-$p$ cutoff $x_0$ falls among the spikes, inside the semicircular bulk, or becomes inactive ($x_0 \le 0$), they derive Results 2 and 3.

In the under-regularized regime ($\ell < \alpha/2 - 1, \alpha > 1$), increasing the width exponent $\rho$ traverses up to four phases: a **low-width phase** ($\rho < \min\{(\alpha-1)/(2\gamma), 1\}$) where $p$ spikes align with the leading target eigenspaces and the unresolved target tail dictates a data-dependent decay $\beta = -(2\gamma-1)\rho$; an **overfitting-before-interpolation phase** ($\beta = \rho+1-\alpha$, for $\alpha < 1+2\gamma$) where extra neurons absorb spurious bulk eigenvalues from label noise, culminating in an **interpolation peak** at $\alpha = \rho+1$ ($\beta = -\frac{2}{3}\ell + \frac{\rho-1}{3}$); a **decay-after-interpolation phase** ($\beta = \alpha-1-\rho$, for $\alpha < 2$) where the spurious noise bulk shrinks with overparameterization; and finally a **full-width plateau** ($\rho > \rho_{\mathrm{eff},1}(\alpha,\gamma)$) matching $p \ge d$ networks. In the over-regularized regime ($\alpha/2-1 < \ell < \alpha-3/2$), strong nuclear norm shrinkage eliminates the noise bulk and interpolation peak entirely, leaving only low-width decay $\beta = -(2\gamma-1)\rho$ followed by a full-width plateau $\phi_2(\alpha,\gamma)$. When $\alpha < \max(1, \ell+3/2)$, **rank collapse** occurs, driving all weights to zero with $\mathcal{E} \sim 1$.

**4. Comparison of Three Optimal Regularization Routes: proving width restriction and pruning achieve Bayes-optimal rates**

Using the full phase diagram, the authors compare three ways to control model complexity: tuning $\ell_2$ regularization at fixed width, tuning finite width at fixed low regularization, and performing post-training spectral pruning on a full-width model (retaining only the top $p_{\mathrm{pruning}}$ eigenvalues). Whenever the model is not width-bottlenecked, setting $\ell = \alpha/2 - 1$ ($\lambda_{\mathrm{opt}} = \Theta(d^{(\alpha-\rho-1)/2})$) recovers the Bayes-optimal rate. Equivalently, in the under-regularized regime, selecting the optimal finite width $\rho_{\mathrm{opt\,width}}^{\mathrm{under\,reg}}$ (equal to $\min\{(\alpha-1)/(2\gamma), 1\}$ across most of the phase diagram, with a possible jump to $\rho_{\mathrm{eff},1}$ when $1 < \alpha < A(\gamma)$ and $G(\gamma,\Delta) < 0$), or training once at full width and pruning to $\rho_{\mathrm{opt\,pruning}} = \min\{(\alpha-1)/(2\gamma), 1\}$, completely suppresses the interpolation peak and attains the exact same Bayes-optimal scaling:

$$
\log_d \mathcal{E}_{\mathrm{Bayes}} \sim \begin{cases} (1-\alpha)\left(1 - \frac{1}{2\gamma}\right), & \alpha < 2\gamma + 1 \\ 2 - \alpha, & \alpha > 2\gamma + 1 \end{cases}
$$

At the level of scaling exponents, architectural width constraints and post-training low-rank pruning are therefore interchangeable with optimal explicit weight decay, with post-training pruning offering the practical advantage of requiring only a single training run on a convex full-width objective.

### Loss & Training
Because numerically differentiating the free energy $\Psi$ directly is unstable for power-law targets, theoretical curves are computed by iterating an equivalent fixed-point system for $(m, q, \Sigma)$ expressed directly in terms of eigenvalue traces and spectral divergences (Eq. 157), averaged over $n_{\mathrm{empirical}} = 16$ fixed $\text{GOE}(d)$ noise realizations. Empirical verification directly minimizes the non-convex ERM objective (Eq. 1) in PyTorch using LBFGS, averaging at least two independent realizations per parameter configuration.

## Key Experimental Results

### Main Results
The primary contribution of the paper is its analytical phase diagram and scaling laws, validated numerically against LBFGS optimization of finite-dimensional quadratic networks ($d = 400$ and $d = 800$). The table below summarizes the excess test error scaling exponents $\beta$ ($\mathcal{E} = \Theta(d^\beta)$) across all regimes from Results 2 and 3 and Appendix B.1:

| Regime & Phase | Conditions | Excess Error Exponent $\beta$ | Trend with Width $p$ |
|---|---|---|---|
| Under-reg. · Low Width | $\ell < \alpha/2-1,\ \rho < \min\{(\alpha-1)/(2\gamma), 1\}$ | $-(2\gamma-1)\rho$ | Decreasing (target tail dominated) |
| Under-reg. · Pre-Interp. Overfitting | $\ell < \alpha/2-1,\ (\alpha-1)/(2\gamma) < \rho < \min(1, \alpha-1)$ | $\rho + 1 - \alpha$ | Increasing (noise bulk fitting) |
| Under-reg. · Interpolation Peak | $\ell < \alpha/2-1,\ \alpha = \rho + 1,\ \rho < 1$ | $-\frac{2}{3}\ell + \frac{\rho-1}{3}$ | Local maximum (exact interpolation) |
| Under-reg. · Post-Interp. Decay | $\ell < \alpha/2-1,\ \min(1,\alpha-1) < \rho < \rho_{\mathrm{eff},1},\ \alpha < 2$ | $\alpha - 1 - \rho$ | Decreasing (shrinking noise bulk) |
| Under-reg. · Full-Width Plateau | $\ell < \alpha/2-1,\ \rho > \rho_{\mathrm{eff},1}(\alpha,\gamma)$ | $\phi_1(\alpha,\gamma)$ | Plateau (matches $p \ge d$) |
| Over-reg. · Low Width | $\alpha/2-1 < \ell < \alpha-3/2,\ \rho < \rho_{\mathrm{eff},2}(\alpha,\gamma,\ell)$ | $-(2\gamma-1)\rho$ | Decreasing (target tail dominated) |
| Over-reg. · Full-Width Plateau | $\alpha/2-1 < \ell < \alpha-3/2,\ \rho > \rho_{\mathrm{eff},2}(\alpha,\gamma,\ell)$ | $\phi_2(\alpha,\gamma)$ | Plateau (no interpolation peak) |
| Rank Collapse | $\alpha < \max(1, \ell+3/2)$ | $0$ ($\mathcal{E} \sim 1$) | Zero weights (no learning) |

### Ablation Study
Five controlled numerical sweeps compare non-asymptotic AMP state evolution curves against PyTorch LBFGS simulations across width $p$, sample size $n$, spectral exponent $\gamma$, noise level $\Delta$, and regularization strength $\ell$:

| Experiment (Figure) | Parameter Setup | Observed Behavior & Theory Agreement |
|---|---|---|
| Width & Sample Sweep (Fig. 1) | $d=400,\ \gamma=1.25,\ \tilde{\lambda}=\sqrt{n/(100d^2)}$ | LBFGS points closely track Result 1 from $p=1$ upward; low-width decay follows $1-2\gamma$, and the optimal-width envelope matches the Bayes-optimal sample rate $-1+1/(2\gamma)$ |
| Over-Reg. Spectral Sweep (Fig. 3L / Fig. 5) | $d=800,\ \alpha=4,\ \ell=1.2,\ \sqrt{\Delta}=0.5$ (also $d=400,\ \alpha=2.5,\ \ell=0.45$) | Across multiple $\gamma$ values, test error decays with exponent $1-2\gamma$ before plateauing, tightly matching state evolution and the Eckart-Young lower bound $\mathcal{E}_{EY}(p)$ |
| Noise-Driven Optimal-Width Jump (Fig. 3R) | $d=400,\ \ell=-0.15,\ \alpha=1.7,\ \gamma=0.6$, varying $\Delta$ | Decreasing label noise $\Delta$ triggers a discontinuous jump of the global optimal width from the low-width local minimum to the onset of the full-width plateau, confirming sign reversal of $G(\gamma,\Delta)$ |
| Noiseless Dual-Regime Check (Fig. 6) | $d=400,\ \Delta=0$; under-reg. $\alpha=1.9,\ell=-0.5$ and over-reg. $\alpha=2.5,\ell=0.1$ | Overfitting vanishes without label noise; under-regularized error decays as $p^{1-2\gamma}$ until $p=n/d$ and plateaus, so larger width and lower regularization are always preferable |
| Regularization Sweep & Double Descent (Fig. 7) | $d=400,\ \alpha=1.8,\ \sqrt{\Delta}=0.5,\ \gamma=0.75$, varying $\ell$ | Lowering $\ell$ produces a pronounced double-descent peak in test error near interpolation while training error flattens; LBFGS matches both state evolution and Result 2 slopes |

### Key Findings
- **Finite width acts as implicit spectral regularization**: In the under-regularized regime, widening the network beyond $(\alpha-1)/(2\gamma)$ lets extra capacity absorb spurious eigenvalues from the GOE noise bulk, worsening test error and causing double descent; choosing the optimal finite width or strong weight decay eliminates this peak.
- **Discontinuous phase transitions at extreme oversampling**: For sufficiently large sample scaling ($\alpha > 2\gamma+1$ under-regularized, or $\alpha > \ell + 3/2 + \gamma$ over-regularized), the test error scaling exponent jumps discontinuously across the width-constrained boundary $\rho = 1$ (e.g., from $-2\gamma$ as $\rho \to 1^-$ to $2-\alpha$ for $\rho > 1$).
- **Non-trivial noise dependence of optimal width**: In the low-regularization, moderate-sample window $1 < \alpha < A(\gamma)$, the low-width local minimum and full-width plateau share the same asymptotic exponent, so the optimal width depends on the sign of a constant $G(\gamma,\Delta)$ and can jump discontinuously as $\Delta$ varies.
- **Rate equivalence across regularization mechanisms**: Optimal weight decay, optimal finite width, and post-training spectral pruning all attain the same Bayes-optimal scaling rates in their respective valid regimes, though post-training pruning avoids repeated cross-validation runs by training once on a convex full-width objective.

## Highlights & Insights
- **Unified spectral lens via matrix sensing**: Rewriting finite-width quadratic networks as rank-constrained PSD matrix sensing places architectural width (hard rank-$p$ spectral truncation) and weight decay (uniform eigenvalue soft-thresholding) on the exact same footing, making the implicit regularization role of width transparent.
- **Clean separation of three overparameterization regimes**: A single phase diagram simultaneously delineates exact training-set interpolation ($\alpha < \min(2, 1+\rho)$), effective-rank saturation where further widening stops changing generalization ($\rho > \rho_{\mathrm{eff},1/2}$), and benign non-convex optimization without spurious local minima ($\rho > 1$, i.e., $p \ge d$).
- **Natural bridge to single-head attention**: Because tied key-query single-head attention relies on the same bilinear quadratic form $\boldsymbol{x}_{\mathrm{in}}WW^\top\boldsymbol{x}_{\mathrm{in}}^\top$, Appendix B.4 extends the finite-width phase diagram conjecture to arbitrary head width $p$ in sequence-to-sequence and sequence-to-label attention models.

## Limitations & Future Work
- **Stylized model and data assumptions**: As the authors acknowledge, analytical tractability requires a shallow centered quadratic network, isotropic Gaussian inputs, and a power-law spectral teacher; the exact scaling exponents are not meant to transfer literally to deep modern architectures or natural data.
- **Lack of rigorous proof for non-asymptotic and non-convex AMP**: Result 1 relies on two heuristic leaps—extending canonical $n=\Theta(d^2)$ AMP equations to arbitrary polynomial scalings, and assuming replica symmetry holds despite the non-convex rank-$p$ constraint (Appendix B notes the replicon stability condition inside the bulk holds only for $n \gg d^2 \log d$).
- **Gap between ERM global minima and gradient dynamics**: The theory characterizes global minimizers of ERM rather than gradient-based trajectories; proving why LBFGS/GD empirically converges to the predicted macroscopic solution in the non-convex $p < d$ regime, as well as analytically computing the transition constant $G(\gamma,\Delta)$, remain open problems.

## Related Work & Insights
- **vs Defilippis et al. (2026b) / Erba et al. (2026)**: Those works established convex nuclear-norm AMP asymptotics and sample scaling laws for full-width ($p \ge d$) quadratic networks; this paper removes the $p \ge d$ restriction via non-convex rank constraints, uncovering all finite-width phases to the left of $\rho_{\mathrm{eff}}$ and proving finite width alone can achieve Bayes-optimal rates.
- **vs Ren et al. (2025) / Ben Arous et al. (2026)**: They study width scaling in feature-learning models from continuous-time population or online SGD dynamical limits governed by training time, whereas this paper analyzes finite-sample ERM, capturing train-test gaps, interpolation peaks, and noise-induced overfitting.
- **vs Martin et al. (2026)**: That work characterizes the long-time stationary states of gradient flow for $1 \ll p \le d$ quadratic networks in the quadratic-sample limit $n \propto d^2$; this paper recovers consistent equations in that asymptotic limit while extending them to general polynomial scalings, power-law targets, and post-training pruning.
- **vs Random Feature / Kernel Scaling Laws (Bordelon et al., 2020; Maloney et al., 2022; Bahri et al., 2024)**: In fixed-feature models, increasing width only improves approximation of a static kernel without altering features; here width directly controls how many target spectral spikes are learned and when spurious noise directions enter the representation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First complete joint width-data-regularization scaling phase diagram for finite-sample ERM in a feature-learning model, revealing rate-level equivalence between width constraints, weight decay, and pruning.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive LBFGS simulations across $(\gamma, \alpha, \ell, \Delta)$ and noiseless settings tightly confirm state evolution, double descent, and optimal-width jumps, though limited to synthetic quadratic tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, intuitive phase diagrams, and thorough appendices covering derivations, replicon checks, pruning, and single-head attention extensions.
- Value: ⭐⭐⭐⭐☆ Provides a sharp, solvable benchmark for understanding how model size, data structure, and implicit spectral regularization interact in feature-learning scaling laws.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When do data mixtures improve scaling laws? Insights from high-dimensional regression.](when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres.md)
- [\[ICLR 2026\] Scaling Laws and Spectra of Shallow Neural Networks in the Feature Learning Regime](../../ICLR2026/learning_theory/scaling_laws_and_spectra_of_shallow_neural_networks_in_the_feature_learning_regi.md)
- [\[ICLR 2026\] Theory of Scaling Laws for In-Context Regression: Depth, Width, Context and Time](../../ICLR2026/learning_theory/theory_of_scaling_laws_for_in-context_regression_depth_width_context_and_time.md)
- [\[ICLR 2026\] Implicit bias produces neural scaling laws in learning curves, from perceptrons to deep networks](../../ICLR2026/learning_theory/implicit_bias_produces_neural_scaling_laws_in_learning_curves_from_perceptrons_t.md)
- [\[ICLR 2027\] "Deep lifts": Neural networks can generalize even with the dumbest optimizer](deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer.md)

</div>

<!-- RELATED:END -->
