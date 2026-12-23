---
title: >-
  [Paper Note] Benign Overfitting Does Not Occur in Diffusion Models
description: >-
  [ICLR 2027][Learning Theory][Diffusion Models] Proves through architecture-free sample complexity lower bounds, linear random feature asymptotics, and CIFAR-10 DDPM experiments that benign overfitting and double descent fail in diffusion models, while time-smoothness and early stopping act as key implicit regularizers.
tags:
  - ICLR 2027
  - Learning Theory
  - Diffusion Models
  - Benign Overfitting
  - Score Matching
date: 2026-12-19
content_hash: 2cf5cc6afc0868a1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# Benign Overfitting Does Not Occur in Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2607.02671](https://arxiv.org/abs/2607.02671)  
**OpenReview**: [https://openreview.net/forum?id=CogAa0mqHD](https://openreview.net/forum?id=CogAa0mqHD)  
**Area**: Learning Theory  
**Keywords**: Diffusion Models, Benign Overfitting, Double Descent, Score Matching, Implicit Regularization  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/](https://en.papernotes.org/ICLR2027/learning_theory/benign_overfitting_does_not_occur_in_diffusion_models/)  

## TL;DR
This paper proves via architecture-free statistical lower bounds, exact asymptotics for linear random feature networks, and high-dimensional CIFAR-10 DDPM experiments that benign overfitting and double descent do not occur in diffusion models; instead, population error follows a classical U-shaped curve in model complexity, and practical generalization relies on implicit regularization from score time-smoothness and early stopping.

## Background & Motivation
In supervised deep learning, benign overfitting and double descent have reshaped generalization theory: highly overparameterized neural networks can interpolate noisy training labels while maintaining strong test performance through implicit minimum-norm bias, producing a test-error curve that peaks near the interpolation threshold and descends again as capacity grows. Because diffusion models (e.g., DDPM, Score SDE) reuse standard deep learning machinery—U-Net backbones, Adam optimization, and a regression-like denoising score matching (DSM) objective—it is tempting to assume that benign overfitting and double descent carry over to score-based generative modeling.

That assumption runs directly into both empirical failures and theoretical tension. When over-trained at high capacity, diffusion models transition from underfitting to generalization and eventually to verbatim memorization of training examples, creating serious privacy vulnerabilities (e.g., Carlini et al., 2023). While recent studies (Pidstrigach, 2022; Bonnaire et al., 2025; Dupuis et al., 2025; Merger & Goldt, 2025) have hinted at memorization under over-training or potential barriers to benign overfitting, a rigorous theoretical and empirical answer to whether benign overfitting is fundamentally impossible in diffusion models—and why score matching diverges from classical regression—remained missing.

The authors attack this gap from the distribution-approximation geometry of score matching and the null-space structure of empirical covariance matrices, linking architecture-independent impossibility bounds to tractable high-dimensional asymptotics and image-generation experiments. **Core idea: prove that empirical and population score matching losses cannot be simultaneously small without exponentially large sample sizes, show that score matching lacks the minimum-norm null-space projection and target-covariance alignment that enable benign overfitting in regression, and establish time-smoothness and early stopping as the implicit regularizers that allow practical diffusion models to generalize.**

## Method

### Overall Architecture
Rather than proposing a new generative sampler, the paper constructs a three-stage analytical and empirical framework that moves from impossibility to mechanism and finally to mitigation. First, without assuming any neural architecture, it derives general statistical lower bounds via relative Fisher information and Girsanov's theorem showing that simultaneously small empirical and population explicit score matching (ESM) losses require exponentially many samples in the intrinsic data dimension. Second, it analyzes two-layer linear random feature neural networks (RFNNs) on isotropic Gaussian data using Marchenko-Pastur random matrix theory to obtain exact proportional asymptotics for both DSM and ESM losses, contrasting them side by side with multi-output regression on the same architecture. Third, it incorporates time-integrated losses (time-smoothness) and gradient-flow early stopping into the same RFNN analysis to quantify implicit regularization, and validates every theoretical prediction on two-layer ReLU RFNNs and continuous-time VP-DDPM U-Nets trained on CIFAR-10.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ornstein-Uhlenbeck Noising Process<br/>& DSM / ESM Objectives"] --> B["Architecture-Free Impossibility Bounds<br/>Relative Fisher Info & Girsanov-TV Sample Lower Bound"]
    B --> C["Exact Asymptotics for Linear RFNNs<br/>Marchenko-Pastur Limit Yields U-Shaped Risk"]
    C --> D["Score Matching vs. Classical Regression<br/>Unique ERM & Missing Null-Space Alignment Drive σ_t^-4 Blow-Up"]
    D -->|How Practice Avoids Overfitting| E["Implicit Regularization via Time-Smoothness & Early Stopping<br/>Ridge Equivalence + Gradient-Flow Time Bound"]
    E --> F["High-Dimensional Empirical Verification<br/>ReLU RFNNs & CIFAR-10 VP-DDPM U-Net"]
```

### Key Designs

**1. Architecture-Free Impossibility Bounds: Proving No Score Network Can Simultaneously Achieve Low Train and Test Loss at Practical Sample Sizes**

To rule out the possibility that the failure of benign overfitting is merely an artifact of a specific network architecture, the authors establish model-agnostic negative results directly from the score matching objective. As a warm-up (Lemma 3.1), for any measurable score function $s$ and any time $t \in (0,T]$, the triangle inequality and marginal equivalence imply that the sum of empirical and population ESM losses is lower bounded by half the expected relative Fisher information between the noised empirical distribution $\hat{p}_t$ and the population distribution $p_t$:

$$\mathbb{E}\big[\widehat{\mathscr{L}}_{\mathrm{ESM}}(s,t)+\mathscr{L}_{\mathrm{ESM}}(s,t)\big]\ge \frac{1}{2}\mathbb{E}\big[\mathscr{J}(\hat{p}_t \| p_t)\big]$$

Because $\hat{p}_t$ evolves under the Ornstein-Uhlenbeck SDE from the discrete empirical measure $n^{-1}\sum_{i=1}^n \delta_{Z_i}$, whenever $\mathscr{J}(\nu) < +\infty$ this lower bound diverges to $+\infty$ as $t \to 0^+$. Theorem 3.1 strengthens this slice-wise bound into a quantitative sample-complexity requirement under full time-integrated weighting $\varpi$ with positive non-decreasing density $w:[\epsilon,T]\to\mathbb{R}_+$. Combining Girsanov's theorem, Pinsker's inequality, Gaussian concentration, and a test-set argument links $\mathrm{TV}(p_\delta,\hat{p}_\delta)$ to the lower Rényi dimension $d'$ of $\nu$ (which equals the manifold dimension for Ahlfors-regular data on a smooth compact manifold). If any random score estimator $\hat{s}$ satisfies $\mathbb{E}_S[\widehat{\mathscr{L}}_{\mathrm{ESM}}(\hat{s},\varpi)] \le \varepsilon$ and any one of $\mathbb{E}_S[\mathscr{L}_{\mathrm{ESM}}(\hat{s},\varpi)] \le \varepsilon$, $\mathbb{E}_S[\mathscr{L}_{\mathrm{ESM}}(\hat{s},\varpi_{\mathrm{ELBO}}^\epsilon)] \le 1/32$, or $\mathrm{KL}(p_\delta \| q_{T-\delta}) \le 1/32$ (for sufficiently small $\delta := w^-(32\varepsilon)$), then the dataset size must satisfy:

$$n \ge \big(8\sqrt{d}\,\sigma_\delta\big)^{-d'/2}$$

Under ELBO weighting ($\varpi_{\mathrm{ELBO}}^\epsilon$) this specializes to $n \ge (8\sigma_\epsilon\sqrt{d})^{-d'/2}$, and under variance weighting $w(t)=\sigma_t^2$ to $n \ge (2(32\varepsilon \vee \sigma_\epsilon)\sqrt{d})^{-d'/2}$. Most strikingly, when $\epsilon=0$, no finite sample size permits benign overfitting at all. Since practical implementations typically set $\epsilon \in \{10^{-3}, 10^{-5}\}$, exponential scaling in $\epsilon^{-d'/2}$ is unattainable in realistic settings.

**2. Exact Asymptotics for Linear RFNNs: Characterizing How Width, Dimension, and Noise Scale Produce a U-Shaped Risk Curve**

While general lower bounds rule out benign overfitting, they do not trace the full test-error curve across model sizes. In Section 4, the authors analyze two-layer linear random feature score networks $s_{W,A}(x)=AWx$ with fixed full-rank Gaussian features $W \in \mathbb{R}^{p\times d}$, trainable readout $A \in \mathbb{R}^{d\times p}$, and isotropic Gaussian data $\nu=\mathrm{N}(0,\beta \mathrm{I}_d)$. Lemma 4.1 derives the exact empirical DSM minimizer at fixed time $t$: letting $\widehat{\mathbf{\Sigma}}_t = \alpha_t^2 \widehat{\mathbf{\Sigma}} + \sigma_t^2 \mathrm{I}_d$, the underparameterized regime ($p<d$) yields $\widehat{A}W = -W^T(W\widehat{\mathbf{\Sigma}}_t W^T)^{-1}W$, whereas in the overparameterized regime ($p \ge d$) every minimizer collapses to the same $p$-independent linear operator $\widehat{A}W = -\widehat{\mathbf{\Sigma}}_t^{-1}$.

In the proportional asymptotic limit $d,n,p \to \infty$ with $p/n \to \psi_p$ and $d/n \to \psi_d$ ($\psi_d,\psi_p>1$), applying the Marchenko-Pastur theorem yields almost-sure limits for both losses (Proposition 4.1):

$$\frac{1}{d}\mathscr{L}_{\mathrm{ESM}}(s_{W,\widehat{A}},t) \to \frac{1}{\alpha_t^2\beta+\sigma_t^2}\left(\frac{\psi_p \wedge \psi_d - 1}{\psi_d}\frac{\alpha_t^4\beta^2}{\sigma_t^4}+\left(1-\frac{\psi_p}{\psi_d}\right)_+\right)+\mathcal{O}\left(\frac{1}{\psi_d}\right)$$

meanwhile the normalized empirical DSM risk converges to $\frac{1}{\psi_d} + (1-\psi_p/\psi_d)_+ + \mathcal{O}(\frac{1}{\psi_d(\psi_p\wedge\psi_d)})$. This formula directly exposes a classical U-shaped curve rather than double descent: increasing $\psi_p$ initially reduces the underfitting term $(1-\psi_p/\psi_d)_+$, but once $\psi_p$ exceeds $\psi_d$, the empirical risk drops to $\mathcal{O}(\psi_d^{-1})$ (near-interpolation) while the population ESM loss is dominated by the first term, exploding at rate $\sigma_t^{-4}$ as $t \to 0^+$ and plateauing without any second descent as width increases further.

**3. Score Matching vs. Classical Regression: Absence of Minimum-Norm Projection and Target-Covariance Alignment**

To pinpoint why the exact same linear RFNN exhibits double descent in regression yet fails catastrophically in score matching, the authors compare against noiseless multi-output regression $Y_i = B_\star Z_i$ in the overparameterized regime $p>d>n$. In regression, $\widehat{\mathbf{\Sigma}}$ has rank $n<d$, leaving a $d(d-n)$-dimensional affine subspace of interpolators $(AW-B_\star)\widehat{\mathbf{\Sigma}}=0$. Taking the ridgeless limit $\lambda \to 0^+$ selects the minimum-norm interpolator, projecting $AW$ orthogonally to $\ker(\widehat{\mathbf{\Sigma}})$ and leaving an excess risk of $\|B_\star \Pi_{\ker(\widehat{\mathbf{\Sigma}})}\mathbf{\Sigma}^{1/2}\|_{\mathrm{F}}^2$, which stays small whenever $B_\star$ aligns with $\mathbf{\Sigma}^{1/2}$ on the null space—the self-induced regularization behind benign overfitting.

Score matching violates both ingredients simultaneously. First, forward noising adds $\sigma_t^2 \mathrm{I}_d$ to the empirical covariance, making $\widehat{\mathbf{\Sigma}}_t$ invertible for every $t>0$; empirical risk minimization therefore uniquely locks $AW = -\widehat{\mathbf{\Sigma}}_t^{-1}$, leaving no under-determined solution space for minimum-norm bias to project out $\ker(\widehat{\mathbf{\Sigma}})$ and forcing the estimator to output $-\sigma_t^{-2}$ along null-space directions. Second, the true score target $-\mathbf{\Sigma}_t^{-1}$ cannot align favorably with $\mathbf{\Sigma}_t^{1/2}$ on the null space: when $\mathbf{\Sigma}$ is rank-deficient, even an orthogonal projection suffers $\|\mathbf{\Sigma}_t^{-1}\Pi_{\ker(\widehat{\mathbf{\Sigma}})}\mathbf{\Sigma}_t^{1/2}\|_{\mathrm{F}}^2 \ge (d-n)\sigma_t^{-2} \to \infty$ as $t \to 0^+$. This structural mismatch explains why null-space overfitting is irreparably harmful in diffusion models.

**4. Implicit Regularization via Time-Smoothness and Early Stopping: Explaining How Practical Diffusion Models Generalize**

If interpolation is fundamentally harmful, how do large overparameterized diffusion models generalize in practice? Section 5 identifies two built-in implicit regularizers in the score matching pipeline. The first is **time-smoothness** from sharing one network across noise levels. Analyzing the extreme time-independent linear network trained under a time weighting $\varpi$ (with $\pi(\mathrm{d}t)\propto \sigma_t^{-2}\varpi(\mathrm{d}t)$), Lemma 5.1 and Remark 5.1 show that its unique minimizer $\widehat{A}W = -\widehat{\mathbf{\Sigma}}_\varpi^{-1}$ is formally equivalent at every small time $t < t_\varpi$ to adding explicit ridge regularization $\lambda_{t,\varpi}\|AW\|^2$ with $2\lambda_{t,\varpi}=\eta_{t,\varpi}(\sigma_\varpi^2-\sigma_t^2)>0$. Proposition 5.1 proves that for $\psi_p>\psi_d>1$, the asymptotic empirical risk is bounded below by $\sigma_\pi^{-2}-\sigma_\varpi^{-2} > 0$ (preventing interpolation whenever $\varpi$ is non-Dirac), while the population ESM loss converges to a finite constant $\mathrm{L}_\pi$, eliminating the $t \to 0^+$ blow-up.

The second mechanism is **early stopping** during training. Studying gradient flow $\frac{\mathrm{d}}{\mathrm{d}\tau}A(\tau) = -p^{-1}\nabla_A(\sigma_t^2\widehat{\mathscr{L}}_{\mathrm{DSM}}(s_{W,A(\tau)},t))$ initialized at $A(0)=0$, the authors prove that as $p \to \infty$ the effective matrix obeys $A(\tau)W \to -\widehat{\mathbf{\Sigma}}_t^{-1}(\mathrm{I}_d - e^{-2\tau\sigma_t^2\widehat{\mathbf{\Sigma}}_t})$. In the proportional limit $d/n \to \psi_d > 1$, Proposition 5.2 yields the exact population risk at training time $\tau$:

$$\frac{1}{d}\overline{\mathcal{E}}_t(\tau,n,d) \to \left(1-\frac{1}{\psi_d}\right)\frac{\big((\alpha_t^2\beta+\sigma_t^2)\sigma_t^{-2}(1-e^{-2\tau\sigma_t^4})-1\big)^2}{\alpha_t^2\beta+\sigma_t^2}+\mathcal{O}\left(\frac{1}{\psi_d}\right)$$

While $\tau \to \infty$ recovers the $\sigma_t^{-4}$ explosion of Proposition 4.1, stopping early at $\tau = \mathcal{O}(\sigma_t^{-2})$ keeps the population ESM loss uniformly bounded as $t \to 0^+$, demonstrating that overfitting and memorization emerge only late in training.

## Key Experimental Results

### Main Results
Because the paper presents its empirical findings primarily as continuous risk curves and generated image strips (without summary numerical tables), the table below consolidates the four main experimental setups, hyperparameters, and observed outcomes:

| Experiment | Model & Data Setup | Key Hyperparameters | Headline Observation |
|------------|--------------------|---------------------|----------------------|
| RFNN Regression vs. Diffusion (Fig. 1) | 2-layer ReLU RFNN; Regression: $n=10^2, d=20$; Diffusion: $\nu=\mathrm{N}(0,d^{-1}\mathrm{I}_d), n=2\times 10^4, d=3$ | $N_g=10, \lambda=10^{-4}$; Diffusion $t=0.1, \kappa=1, p \in [2, 10^4]$; Regression $p \in [5, 400]$ | Regression displays classical double descent; diffusion test error forms a U-shape that plateaus at high width with no second descent or benign overfitting |
| Linear RFNN Asymptotics (Fig. 3) | 2-layer linear RFNN (Assumption 4.1); uniform $\pi$ on $[0,T]$ | Fixed $t=0.1$ varying $\psi_p$; fixed $\psi_d=10^2$ varying $t$ | U-shaped ESM loss in $\psi_p$; $\sigma_t^{-4}$ blow-up as $t \to 0^+$ in overparameterized regime; time-smoothness raises train loss while lowering test loss |
| High-Dim DDPM Capacity Sweep (Fig. 2) | Continuous-time VP-DDPM U-Net (4 resolutions $32\to 4$, 16×16 self-attention) on CIFAR-10 (1,000 train / 10,000 test) | $\text{NF} \in \{2,4,8,16,32,64,128\}$, Adam + 10% dropout, EMA 0.9999, 1,000,000 steps (min train-loss checkpoint) | Both test DSM loss and population NLL (bpd) follow a U-shaped curve in NF; DDIM samples shift from poor quality (small NF) to generalization to exact training-set memorization (large NF) |
| High-Dim Implicit Regularization (Fig. 4 & Fig. 5) | Same VP-DDPM U-Net; Fig. 4 uses time-independent U-Net; Fig. 5 uses standard time-conditioned U-Net | Fig. 4: $t=0.1$, trained on $[t,t+r]$ with $r \in [10^{-4}, 0.5]$; Fig. 5: full training trajectory across steps | Fig. 4: increasing $r$ monotonically raises train error at $t$ while test error decreases then rises; Fig. 5: a unique optimal stopping step keeps test error controlled as NF grows |

### Ablation Study
In place of architectural module ablations, the paper systematically isolates regularization mechanisms and training regimes; the table summarizes their contrasting behaviors:

| Config / Mechanism Control | Empirical (Train) Error Behavior | Population (Test) ESM / NLL Behavior | Note |
|----------------------------|----------------------------------|--------------------------------------|------|
| No time-smoothness (independent weights per $t$) | Drops to $\mathcal{O}(\psi_d^{-1})$ in overparameterized regime (near-interpolation) | Blows up as $\sigma_t^{-4}$ for $t \to 0^+$; U-shaped in width | Matches Prop. 4.1 & Fig. 3 (purple); overfitting irreparably harms generalization |
| With time-smoothness (shared weights across $[t,t+r]$) | Bounded below by $\sigma_\pi^{-2}-\sigma_\varpi^{-2}$; increases monotonically with $r$ | Remains bounded ($\mathrm{L}_\pi$) as $t \to 0^+$; decreases then increases with $r$ on CIFAR-10 | Matches Prop. 5.1 & Fig. 4; acts as small-time ridge regularization with a bias-variance tradeoff in $r$ |
| Trained to convergence ($\tau \to \infty$, min train-loss ckpt) | Continues decreasing to interpolation | U-shaped in NF; verbatim memorization of nearest training images at large NF | Matches Fig. 2; confirms classical bias-variance tradeoff in deep U-Nets |
| Early stopping ($\tau = \mathcal{O}(\sigma_t^{-2})$ / optimal step) | Stops prior to full interpolation | Uniformly bounded as $t \to 0^+$; test error does not grow with NF on CIFAR-10 | Matches Prop. 5.2 & Fig. 5; memorization arises late in training and is prevented by early stopping |

### Key Findings
- **No second descent across scales**: Both two-layer ReLU random feature diffusion networks (Fig. 1, right) and converged CIFAR-10 VP-DDPM U-Nets (Fig. 2) exhibit a classical U-shaped population loss (and bpd) curve as model width increases, progressing cleanly from underfitting to generalization to exact training-image memorization.
- **Time-smoothness induces a concrete bias-variance tradeoff**: In the time-independent DDPM U-Net experiment at $t=0.1$ (Fig. 4), widening the training interval $[t,t+r]$ from $r=10^{-4}$ to $0.5$ steadily increases training error (suppressing overfitting), while test error first drops substantially and later rises for overly large $r$, confirming both the implicit ridge benefit and the cost of excessive temporal smoothing.
- **Early stopping neutralizes capacity-driven overfitting**: Tracking test error over 1,000,000 training steps across U-Net widths $\text{NF} \in \{2,\dots,128\}$ (Fig. 5) reveals that overfitting occurs late in optimization; stopping at the optimal iteration eliminates the test-error degradation caused by larger parameter counts.

## Highlights & Insights
- **Pinpointing the exact algebraic split between regression and score matching**: Rather than attributing the difference vaguely to generative vs. discriminative modeling, the authors place multi-output regression and score matching on the same linear RFNN and show that the noise term $\sigma_t^2\mathrm{I}_d$ eliminates the under-determined subspace needed for minimum-norm projection while $-\mathbf{\Sigma}_t^{-1}$ cannot align with $\mathbf{\Sigma}_t^{1/2}$ on $\ker(\widehat{\mathbf{\Sigma}})$. This turns a broad intuition into a sharp mathematical diagnosis.
- **Revealing why cross-time weight sharing regularizes small-noise scores**: Training one network across all noise levels is usually motivated by parameter efficiency, yet Lemma 5.1 and Remark 5.1 prove that at small times $t < t_\varpi$ it is formally equivalent to explicit ridge regularization with penalty proportional to $\sigma_\varpi^2 - \sigma_t^2$. This cleanly explains how standard diffusion implementations mitigate small-time score blow-up.
- **Actionable implications for memorization and privacy**: Theorem 3.1's sample lower bound $(8\sqrt{d}\sigma_\delta)^{-d'/2}$ highlights why low intrinsic manifold dimension ($d'$) and reverse-process early stopping ($\epsilon > 0$) are crucial for generalization, and warns that training overparameterized diffusion models to near-zero training loss on finite data will systematically induce memorization unless countered by early stopping or temporal regularization.

## Limitations & Future Work
- **Fine-grained asymptotics restricted to linear RFNNs and isotropic Gaussian data**: Sections 4 and 5 rely on Assumption 4.1 (two-layer linear networks with $\nu=\mathrm{N}(0,\beta\mathrm{I}_d)$). Although ReLU RFNNs and CIFAR-10 U-Nets empirically confirm the qualitative behavior, exact asymptotics for nonlinear activations, feature learning, and anisotropic or multimodal manifold data remain open.
- **Time-smoothness analysis models only the completely time-independent extreme**: Section 5.1 treats a score network with zero time dependence as a tractable proxy for time-smoothness; extending the theory to quantitatively relate temporal Lipschitz smoothness of modern sinusoidal-embedded U-Nets or DiTs to optimal window sizes $r$ is a natural next step.
- **Small-scale high-dimensional testbed and curve-only reporting**: The CIFAR-10 experiments restrict training to 1,000 images to induce overfitting reliably and report curves/samples rather than numerical tables or FID scores; verifying the same U-shaped curves and early-stopping dynamics on larger datasets, latent diffusion models, and flow matching objectives would broaden empirical coverage.

## Related Work & Insights
- **vs Bartlett et al. (2020) / Belkin et al. (2019) / Mei & Montanari (2022) (Benign Overfitting & Double Descent in Regression)**: These foundational works establish that overparameterized linear and random feature regression achieve benign overfitting and double descent via minimum-norm bias and target-covariance alignment. This paper demonstrates within the same random feature paradigm that score matching breaks both mechanisms, showing supervised generalization theory does not transfer to diffusion models.
- **vs Merger & Goldt (2025) / George et al. (2025, 2026) (Linear & Random Feature Diffusion Analysis)**: Prior studies analyzed null-space overfitting in regularized linear diffusion models and learning curves of random feature score matching. This paper unifies exact linear RFNN asymptotics and extends them to time-integrated losses (time-smoothness) and gradient-flow early stopping, explaining how practical models avoid the theoretical blow-up.
- **vs Bonnaire et al. (2025) / Ye et al. (2026) / Farghly et al. (2026b) (Memorization Lower Bounds & Dynamical Regularization)**: Ye et al. (2026) link relative Fisher information to DSM differences on mixture data and Bonnaire et al. (2025) examine dynamical implicit regularization. Theorem 3.1 here removes restrictive log-Sobolev or mixture assumptions, leveraging the lower Rényi dimension $d'$ to derive an architecture-free exponential sample lower bound for time-integrated losses that complements dynamical early-stopping analyses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorously refutes the widespread intuition that benign overfitting and double descent carry over to diffusion models, and cleanly identifies the null-space alignment split from regression.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Bridges ReLU RFNNs, exact linear asymptotic plots, and CIFAR-10 VP-DDPM U-Nets cleanly, though high-dimensional tests use a 1,000-image subset and omit summary numerical tables/FID.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear progression from general impossibility theorems to solvable linear models and implicit regularization mechanisms, balancing rigor with intuition.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational theoretical lens for understanding the generalization-memorization tradeoff, privacy risks, and why early stopping and cross-time sharing are essential in diffusion training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)
- [\[NeurIPS 2025\] Transfer Learning for Benign Overfitting in High-Dimensional Linear Regression](../../NeurIPS2025/learning_theory/transfer_learning_for_benign_overfitting_in_high-dimensional_linear_regression.md)
- [\[ICLR 2026\] Implicit Regularisation in Diffusion Models: An Algorithm-Dependent Generalisation Analysis](../../ICLR2026/learning_theory/implicit_regularisation_in_diffusion_models_an_algorithm-dependent_generalisatio.md)
- [\[ICLR 2026\] Risk Phase Transitions in Spiked Regression: Alignment Driven Benign and Catastrophic Overfitting](../../ICLR2026/learning_theory/risk_phase_transitions_in_spiked_regression_alignment_driven_benign_and_catastro.md)

</div>

<!-- RELATED:END -->
