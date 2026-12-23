---
title: >-
  [Paper Note] Exact Posterior Score Estimation for Solving Linear Inverse Problems
description: >-
  [NeurIPS 2026][Others][Inverse Problems] Closed-form exact posterior score estimation reduces linear Gaussian inverse problem sampling to anisotropic denoising at a measurement-driven pivot without likelihood gradients.
tags:
  - NeurIPS 2026
  - Others
  - Inverse Problems
  - Diffusion Models
  - Posterior Sampling
date: 2026-10-30
content_hash: 858c5b6a3b8abedd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems/) for clean math rendering, diagrams, and cross-venue search.

# Exact Posterior Score Estimation for Solving Linear Inverse Problems

**Conference**: NeurIPS 2026  
**arXiv**: [2606.17048](https://arxiv.org/abs/2606.17048)  
**OpenReview**: [https://openreview.net/forum?id=7u8YcL4Z4P](https://openreview.net/forum?id=7u8YcL4Z4P)  
**Code**: [https://github.com/oxml/eps](https://github.com/oxml/eps)  
**Area**: Image Restoration  
**Keywords**: linear inverse problems, posterior score estimation, diffusion models, anisotropic denoising, Bayesian inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems/](https://en.papernotes.org/NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems/)  

## TL;DR
This paper derives the closed-form exact posterior score for linear Gaussian inverse problems under general Gaussian interpolants, shows that posterior sampling reduces to anisotropic denoising at an operator-dependent shifted pivot, and proposes EPS, a denoising objective that preserves pretraining structure and achieves superior fidelity and perceptual quality without likelihood gradients or projections.

## Background & Motivation
Linear inverse problems—such as super-resolution, deblurring, and inpainting—aim to recover an unknown high-dimensional signal from noisy, degraded linear measurements. In imaging and scientific disciplines, the forward operator is typically ill-conditioned or rank-deficient, meaning that multiple candidate signals can generate the identical observation. In such under-determined regimes, recovering the full posterior distribution to quantify reconstruction uncertainty is fundamentally more important than returning an isolated point estimate. Diffusion and flow-based generative models offer expressive empirical data priors learned by reversing Gaussian noise corruptions. However, using these priors to solve inverse problems requires sampling along trajectories driven by the conditional posterior score, whereas standard diffusion pretraining only provides the unconditional prior score.

Existing approaches to bridge this gap fall into two primary families, both suffering from structural limitations. Training-free solvers keep a pretrained unconditional denoiser frozen and incorporate measurement-matching guidance at each reverse step (such as DPS, DDNM, $\Pi$GDM, and manifold-preserving guided diffusion). Because the measurement likelihood intractable in closed form for general data priors, these methods rely on first-order Taylor expansions, manifold projections, or isotropic Gaussian heuristics. These approximations introduce systematic errors that accumulate over reverse-time steps, causing oversmoothing, hallucinated artifacts, or severe compute overhead from differentiating through the denoiser network. Conversely, training-based conditional models (such as Palette, InvFusion, or Schrödinger bridges) train a task-specific network directly on measurement-conditioned pairs. By feeding the raw measurement into the network alongside the noised state, these methods discard the pristine marginal structures of standard diffusion pretraining, forcing the network to learn the forward operator end-to-end and sacrificing the ability to cleanly warm-start from pretrained unconditional weights.

This paper establishes that for linear Gaussian inverse problems, the posterior marginal is formed by multiplying two Gaussian kernels with the data prior. By completing the square on the joint quadratic form, the entire measurement and latent state dependence collapses into an analytical Bayesian fusion point—termed the posterior pivot—under an operator-induced anisotropic noise covariance. Posterior sampling is thus shown to be strictly equivalent to standard denoising, altered only by querying the network at a shifted pivot under anisotropic noise. **Core idea: by deriving the exact posterior score in closed form, posterior sampling is reduced to anisotropic denoising at a measurement-driven shifted pivot $\mu_\star$, enabling the EPS training objective that preserves standard pretraining geometry and reuses base samplers without likelihood gradients.**

## Method

### Overall Architecture
EPS reformulates posterior sampling for linear Gaussian inverse problems $y = A x_0 + \eta$ with $\eta \sim \mathcal{N}(0, \sigma_y^2 I_m)$ under general Gaussian interpolants $x_t = \alpha_t x_0 + \beta_t \epsilon$. The posterior marginal density $p(x_t|y) \propto \int p(x_t|x_0) p(y|x_0) p_{\text{data}}(x_0) \mathrm{d}x_0$ involves two Gaussian likelihood factors. By completing the square with respect to $x_0$, the integrand's quadratic form is shown to pivot about a deterministic vector $\mu_\star(x_t, y, t)$ with precision matrix $\Sigma_\star^{-1}(t) = \frac{\alpha_t^2}{\beta_t^2} I_d + \frac{1}{\sigma_y^2} A^\top A$.

Instead of querying the denoiser at $x_t$ and adding an approximate likelihood correction gradient, EPS evaluates an anisotropic denoiser directly at the shifted pivot $\mu_\star$. Because the pivot is computed via structured linear algebra in less than 1 ms per step, and conditional on $x_0$ the pivot $\mu_\star$ naturally follows a Gaussian distribution centered at $x_0$ with covariance $\Sigma_\star(t)$, EPS constructs an $L_2$ denoising regression objective identical in functional form to standard pretraining. At inference time, EPS seamlessly runs the backbone's native ODE/SDE numerical sampler (such as EDM Euler ODE), replacing every denoiser query with the pivot-conditioned denoiser $D_\theta(\mu_\star, y, t)$, entirely eliminating backward gradients, manifold projections, and inner optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: measurement y and current reverse state x_t"] --> B["Operator-driven posterior pivot and covariance computation<br/>solve structured linear system for mu_star and Sigma_star"]
    B --> C["Anisotropic denoiser forward evaluation<br/>network query evaluated at pivot mu_star instead of x_t"]
    C --> D["Anisotropic Tweedie exact score reconstruction<br/>direct mapping to posterior score and flow velocity"]
    D --> E["Gradient-free reverse trajectory step<br/>reuse backbone standard ODE/SDE numerical sampler"]
    E -->|iterative reverse sampling| F["Output calibrated high-fidelity sample x_0"]
```

### Key Designs

**1. Operator-driven posterior pivot and anisotropic covariance: closed-form Bayesian fusion**
Prior training-free solvers approximate the measurement-matching score $\nabla_{x_t} \log p(y|x_t)$ by taking derivatives at the isotropic latent state $x_t$, ignoring that the measurement $y$ geometrically alters the state space. By factorizing the Gaussian transition kernel $p(x_t|x_0) = \mathcal{N}(x_t; \alpha_t x_0, \beta_t^2 I_d)$ and observation model $p(y|x_0) = \mathcal{N}(y; A x_0, \sigma_y^2 I_m)$, the joint quadratic exponent in $x_0$ is shown to pivot exactly about $\mu_\star$. The anisotropic covariance $\Sigma_\star(t)$ and posterior pivot $\mu_\star(x_t, y, t)$ are defined as:
$$
\Sigma_\star(t) = \left( \frac{\alpha_t^2}{\beta_t^2} I_d + \frac{1}{\sigma_y^2} A^\top A \right)^{-1}, \qquad \mu_\star(x_t, y, t) = \Sigma_\star(t) \left( \frac{\alpha_t}{\beta_t^2} x_t + \frac{1}{\sigma_y^2} A^\top y \right)
$$
The posterior pivot represents the precision-weighted Bayesian fusion of the current state $x_t$ and measurement $y$ before the data prior is integrated. Directions measured by $A^\top A$ acquire high precision (low variance), while unobserved directions in the nullspace retain higher uncertainty. For standard linear operators, this matrix inversion is computationally lightweight: $A^\top A$ is diagonal for inpainting masks, block-diagonal for average-pooling super-resolution, and diagonalized via 2D FFT for circular deblurring convolutions, incurring negligible sub-millisecond cost per sampling step.

**2. Anisotropic Tweedie identity and exact posterior score: exposing prior guidance bias**
By extending Tweedie's formula to Gaussian smoothing with an arbitrary positive-definite covariance matrix $\Sigma$, the optimal denoiser $D_\Sigma(\mu) = \mathbb{E}[x_0 | x_0 + \xi = \mu]$ with $\xi \sim \mathcal{N}(0, \Sigma)$ satisfies $D_\Sigma(\mu) = \mu + \Sigma \nabla_\mu \log p_{\text{data}}^\Sigma(\mu)$. Applying this relation to the Gaussian-smoothed posterior marginal yields Theorem 1, expressing the exact posterior score as:
$$
\nabla_{x_t} \log p(x_t|y) = \frac{1}{\beta_t^2} \left( \alpha_t D_{\Sigma_\star(t)}(\mu_\star(x_t, y, t)) - x_t \right)
$$
Subtracting the unconditional score reveals that the true measurement guidance equals $\frac{\alpha_t}{\beta_t^2} (D_{\Sigma_\star(t)}(\mu_\star) - D_t(x_t))$. This identity exposes why training-free methods like DPS, DDNM, and $\Pi$GDM introduce persistent bias: they evaluate the neural denoiser at $x_t$ rather than at the posterior pivot $\mu_\star$, and approximate the posterior denoising expectation using unconditional estimates. They query the network at an incorrect geometry, whereas the true posterior denoiser requires querying at the shifted, measurement-aware pivot $\mu_\star$.

**3. Isotropic simulation for EPS training: seamless transfer of pretraining priors**
While the pivot and covariance are analytically tractable, evaluating the denoiser $D_{\Sigma_\star(t)}(\mu_\star) = \mathbb{E}[x_0 | x_t, y]$ requires the intractable empirical data distribution $p_{\text{data}}$. A pretrained denoiser trained under isotropic Gaussian noise cannot be deployed directly without adaptation to the anisotropic covariance $\Sigma_\star(t)$. Proposition 3 establishes that if $x_t = \alpha_t x_0 + \beta_t \epsilon$ and $y = A x_0 + \sigma_y \eta$ are independently generated with standard isotropic Gaussians $\epsilon \sim \mathcal{N}(0, I_d)$ and $\eta \sim \mathcal{N}(0, I_m)$, then conditional on $x_0$, the pivot satisfies $\mu_\star(x_t, y, t) | x_0 \sim \mathcal{N}(x_0, \Sigma_\star(t))$. Consequently, the exact anisotropic corruption is induced automatically by computing the pivot, without requiring matrix factorizations or direct anisotropic noise sampling. The EPS objective is formulated as:
$$
\mathcal{L}_{\text{EPS}}(\theta) = \mathbb{E}_{x_0, y, t, \epsilon, \eta} \left[ w(t) \| D_\theta(\mu_\star(x_t, y, t), y, t) - x_0 \|^2 \right]
$$
Because this objective preserves the squared-error regression to the clean target $x_0$, EPS can be trained from scratch or efficiently fine-tuned from a pretrained unconditional checkpoint in just a few epochs (e.g., 10 epochs), converging far faster than conditional bridges.

**4. High-noise posterior-mean limit: versatile single-step MMSE estimation**
In the high-noise limit as $\sigma_t \to \infty$ (under EDM parameterization $\alpha_t = 1, \beta_t = \sigma_t$), the posterior pivot converges to $\mu_\star(x_t, y, t) \to A^\dagger y + P_{\mathcal{N}(A)} x_t$, where $A^\dagger$ is the Moore-Penrose pseudo-inverse and $P_{\mathcal{N}(A)} = I - A^\dagger A$ is the orthogonal projector onto the nullspace of $A$. In this regime, a single denoiser evaluation satisfies $D_{\Sigma_\star(t)}(\mu_\star) \to \mathbb{E}[x_0|y]$. This provides EPS with a dual operational regime: evaluating the model once at $\sigma_{\max}$ (NFE=1) yields the deterministic conditional mean with minimal MSE and superior PSNR, while running multi-step reverse trajectories (e.g., 20 or 100 NFE) produces diverse, sharp posterior samples with calibrated distribution metrics.

## Key Experimental Results

### Main Results
Quantitative evaluations were conducted across five canonical linear inverse problems on ImageNet-64 and FFHQ-64: random inpainting (70% missing pixels), centered box inpainting, $4\times$ average-pooling super-resolution, Gaussian deblurring, and motion deblurring, with additive observation noise $\sigma_y = 0.05$. Evaluation covers distortion fidelity (PSNR, SSIM), perceptual realism (LPIPS, FID), and distributional calibration (MMD and CRPS in pixel and Inception feature spaces).

| Task | Method | NFE | PSNR (↑) | SSIM (↑) | LPIPS (↓) | FID (↓) | CRPS-Inc (↓) |
|---|---|---|---|---|---|---|---|
| **Random Inpaint** (70% mask) | DPS | 250 | 21.56 | 0.6573 | 0.2158 | 183.94 | 9.89 |
| | DDNM | 100 | 22.63 | 0.7127 | 0.1758 | 138.53 | 7.99 |
| | $\Pi$GDM | 100 | 23.95 | 0.7780 | 0.1198 | 99.60 | 6.32 |
| | Palette | 100 | 24.09 | 0.7869 | 0.1011 | 81.88 | 5.52 |
| | **EPS (Ours)** | **100** | **24.34** | **0.7948** | **0.0979** | **79.60** | **5.41** |
| | **EPS (Ours)** | **20** | **24.87** | **0.8122** | **0.0910** | **77.06** | **5.44** |
| | **EPS (Ours)†** | **1** | **26.60** | **0.8580** | **0.0933** | **88.59** | **8.32** |
| **Box Inpaint** | DPS | 250 | 19.44 | 0.6587 | 0.1891 | 142.05 | 8.19 |
| | DDNM | 100 | 20.38 | 0.7049 | 0.1824 | 125.82 | 7.54 |
| | $\Pi$GDM | 100 | 20.53 | 0.7292 | 0.1490 | 104.50 | 6.50 |
| | Palette | 100 | 21.12 | 0.7541 | 0.1218 | 92.73 | 5.93 |
| | **EPS (Ours)** | **100** | **21.24** | **0.7569** | **0.1196** | **91.07** | **5.84** |
| | **EPS (Ours)** | **20** | **21.72** | **0.7667** | **0.1166** | **90.12** | **5.90** |
| | **EPS (Ours)†** | **1** | **23.60** | **0.7908** | **0.1514** | **129.11** | **10.38** |
| **Super-Resolution** ($4\times$) | DPS | 250 | 19.59 | 0.4511 | 0.3367 | 200.98 | 10.36 |
| | DDNM | 100 | 21.10 | 0.5523 | 0.3055 | 169.94 | 9.74 |
| | $\Pi$GDM | 100 | 20.25 | 0.5318 | 0.2499 | 144.36 | 8.05 |
| | Palette | 100 | 20.24 | 0.5364 | 0.2220 | 128.76 | 7.33 |
| | **EPS (Ours)** | **100** | **20.25** | **0.5369** | **0.2207** | **128.80** | **7.35** |
| | **EPS (Ours)** | **20** | **20.90** | **0.5692** | **0.2127** | **129.13** | **7.54** |
| | **EPS (Ours)†** | **1** | **22.78** | **0.6530** | **0.2455** | **182.92** | **13.47** |
| **Gaussian Deblur** | DPS | 250 | 25.05 | 0.7804 | 0.1511 | 158.46 | 8.96 |
| | $\Pi$GDM | 100 | 28.13 | 0.8785 | 0.0742 | 66.10 | 5.68 |
| | Palette | 100 | 29.15 | 0.9010 | 0.0491 | 46.62 | 4.11 |
| | **EPS (Ours)** | **100** | **29.18** | **0.9015** | **0.0486** | **46.55** | **4.11** |
| | **EPS (Ours)** | **20** | **29.68** | **0.9108** | **0.0449** | **44.25** | **4.13** |
| | **EPS (Ours)†** | **1** | **28.82** | **0.9194** | **0.0606** | **56.53** | **7.73** |
| **Motion Deblur** | DPS | 250 | 25.63 | 0.7981 | 0.1398 | 162.66 | 9.82 |
| | $\Pi$GDM | 100 | 25.89 | 0.8205 | 0.1031 | 93.75 | 6.63 |
| | Palette | 100 | 27.02 | 0.8582 | 0.0680 | 62.86 | 4.81 |
| | **EPS (Ours)** | **100** | **27.62** | **0.8661** | **0.0647** | **61.29** | **4.70** |
| | **EPS (Ours)** | **20** | **28.17** | **0.8791** | **0.0606** | **59.11** | **4.76** |
| | **EPS (Ours)†** | **1** | **26.56** | **0.8613** | **0.1079** | **97.59** | **9.91** |

Note: † denotes single-evaluation NFE=1 posterior-mean mode $D_\theta(\mu_\star, \sigma_{\max})$ estimating $\mathbb{E}[x_0|y]$.

### Ablation Study
The input configuration ablation isolates the exact contribution of the shifted pivot $\mu_\star$ versus raw state conditioning $[x_t, y, t]$ (Palette), while controlling for backbone architecture, compute budget, and EDM warm-starting (evaluated at NFE=100 on FFHQ-64 with EDM Euler ODE):

| Dataset / Task | Input Configuration | PSNR (↑) | SSIM (↑) | LPIPS (↓) | FID (↓) | CRPS-Inc (↓) | Note |
|---|---|---|---|---|---|---|---|
| **FFHQ-64 (Average)** | $[x_t, y, t]$ (Palette) | 26.03 | 0.8590 | 0.0626 | 31.50 | 3.86 | baseline conditioning without shifted pivot |
| | $[\mu_\star, t]$ | 26.39 | 0.8583 | 0.0632 | 31.34 | 3.81 | shifted pivot alone, omitting raw $y$ |
| | $[\mu_\star, \Sigma_\star, t]$ | 26.62 | 0.8636 | 0.0603 | 30.20 | 3.76 | adding per-component covariance channels |
| | **$[\mu_\star, y, t]$ (EPS)** | **26.69** | **0.8661** | **0.0590** | **29.94** | **3.73** | full model with pivot and observation anchor |
| **FFHQ Random Inpaint** | $[x_t, y, t]$ (Palette) | 25.76 | 0.8809 | 0.0593 | 33.30 | 3.87 | raw state under 70% pixel masking |
| | $[\mu_\star, t]$ | 24.87 | 0.8564 | 0.0698 | 37.92 | 4.08 | pivot alone without auxiliary measurement |
| | $[\mu_\star, \Sigma_\star, t]$ | 26.00 | 0.8845 | 0.0546 | 32.10 | 3.76 | explicit anisotropic covariance improves calibration |
| | **$[\mu_\star, y, t]$ (EPS)** | **26.16** | **0.8879** | **0.0533** | **31.87** | **3.75** | optimal configuration |
| **FFHQ Motion Deblur** | $[x_t, y, t]$ (Palette) | 27.79 | 0.9099 | 0.0404 | 28.23 | 3.59 | baseline fails to invert convolution cleanly |
| | $[\mu_\star, t]$ | 30.23 | 0.9334 | 0.0314 | 23.24 | 3.18 | FFT pivot inverts blur directly (+2.44 dB) |
| | **$[\mu_\star, y, t]$ (EPS)** | **30.27** | **0.9339** | **0.0311** | **23.10** | **3.18** | robust convergence across metrics |

### Key Findings
- **The shifted pivot $\mu_\star$ is the primary driver of performance gains**: Replacing $x_t$ with $\mu_\star$ yields monotonic improvements across all fidelity and distributional metrics on both FFHQ and ImageNet. For motion deblurring on FFHQ, incorporating $\mu_\star$ improves PSNR from 27.79 dB to 30.27 dB and reduces FID from 28.23 to 23.10.
- **Dramatic sampling efficiency improvements**: Training-free baselines require 100 to 250 NFE yet continue to lag behind EPS. EPS plateaus within ~20 NFE across all tasks, delivering an order-of-magnitude reduction in denoiser function evaluations compared to gradient-guided alternatives.
- **Flexible point estimation versus posterior coverage**: The NFE=1 single-step Tweedie evaluation delivers highest PSNR/SSIM by outputting the conditional MMSE estimate $\mathbb{E}[x_0|y]$ (e.g., 26.60 dB on ImageNet random inpainting), whereas multi-step sampling explores the posterior modes with rich high-frequency textures and superior calibration.

## Highlights & Insights
- **Exact closed-form mathematical reduction**: By framing posterior marginalization as a Gaussian product, the paper shows that linear inverse problems do not alter the foundational denoising identity, but merely shift the evaluation point to $\mu_\star$ under an anisotropic noise covariance $\Sigma_\star(t)$.
- **Gradient-free and projection-free inference**: Reverse trajectories run with identical compute per step as unconditional models without taking gradients through neural networks or solving constrained projections.
- **Isotropic noise induces anisotropic corruption**: The sampling identity proves that standard independent Gaussian corruptions naturally induce the exact anisotropic posterior noise distribution upon pivot computation, bypassing expensive matrix Cholesky factorizations during training.

## Limitations & Future Work
- **Restriction to linear Gaussian degradation**: The closed-form derivation strictly assumes a linear forward operator $A$ and additive Gaussian observation noise $\eta$. Nonlinear forward models (e.g., phase retrieval or nonlinear optical distortion) require local tangent linearizations.
- **Extension to latent diffusion models (LDMs)**: In latent models (e.g., Stable Diffusion), a linear operator defined in pixel space becomes highly nonlinear when projected through the image decoder into latent space, complicating analytical pivot calculations.
- **Handling blind inverse problems**: The formulation requires exact knowledge of the operator $A$ and noise scale $\sigma_y$. Extending the framework to estimate unknown blur kernels or noise parameters concurrently remains an open problem.

## Related Work & Insights
- **vs Training-Free Guidance (DPS, $\Pi$GDM, DDNM)**: Training-free solvers evaluate the denoiser at the unconditional point $x_t$ and approximate measurement likelihoods via first-order gradients. EPS resolves this bias by computing the exact analytical pivot $\mu_\star$, eliminating inference gradients entirely.
- **vs Conditional & Bridge Models (Palette, InvFusion, I2SB)**: Methods that feed raw measurements or construct measurement-to-data Schrödinger bridges abandon the pretrained isotropic denoising marginals. EPS preserves the standard pretraining denoising target, enabling fast warm-start fine-tuning in ~10 epochs.
- **vs GLASS**: GLASS establishes exact sampling only when $A^\top A$ is proportional to the identity matrix (isotropic noise covariance). EPS generalizes the principle to arbitrary anisotropic linear Gaussian inverse problems via lightweight fine-tuning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Closed-form exact posterior score derivation providing a unified bridge between Bayesian inverse problems and diffusion models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 tasks, 2 benchmark datasets, multiple sampling budgets, and distributional calibration metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, rigorous explanations of prior method limitations, and clear exposition.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly efficient, principled paradigm for solving linear inverse problems with diffusion priors.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Principled Design of Diffusion-based Optimizers for Inverse Problems](https://en.papernotes.org/NeurIPS2026/image_restoration/principled_design_of_diffusion-based_optimizers_for_inverse_problems/)
- [\[ICML 2026\] Solving Inverse Problems with Flow-based Models via Model Predictive Control](../../ICML2026/image_restoration/solving_inverse_problems_with_flow-based_models_via_model_predictive_control.md)
- [\[ICML 2026\] Learning Normalized Energy Models for Linear Inverse Problems](../../ICML2026/image_restoration/learning_normalized_energy_models_for_linear_inverse_problems.md)
- [\[CVPR 2025\] FiRe: Fixed-points of Restoration Priors for Solving Inverse Problems](../../CVPR2025/image_restoration/fire_fixed-points_of_restoration_priors_for_solving_inverse_problems.md)
- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)

</div>

<!-- RELATED:END -->
