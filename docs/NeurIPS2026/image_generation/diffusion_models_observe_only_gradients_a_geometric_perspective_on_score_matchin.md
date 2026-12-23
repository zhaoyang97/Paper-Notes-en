---
title: >-
  [Paper Note] Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Models] By applying a weighted Helmholtz-Hodge decomposition to score matching errors, this paper proves that only the gradient component affects reverse marginal Fokker-Planck dynamics while the solenoidal component is structurally invisible, thereby deriving a strictly tighter KL divergence upper bound and a sample-free dual Sobolev estimator that correlates substantially better with image generation quality (FID).
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Diffusion Models"
  - "Score Matching Errors"
  - "Helmholtz-Hodge Decomposition"
  - "Fokker-Planck Equation"
  - "KL Divergence Bound"
content_hash: 4247f2d60d35a962
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors

**Conference**: NeurIPS 2026  
**arXiv**: [2606.06179](https://arxiv.org/abs/2606.06179)  
**OpenReview**: [https://openreview.net/forum?id=ZfRxNzTSSZ](https://openreview.net/forum?id=ZfRxNzTSSZ)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Score Matching Errors, Helmholtz-Hodge Decomposition, Fokker-Planck Equation, KL Divergence Bound  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin/)  

## TL;DR
By applying a weighted Helmholtz-Hodge decomposition to score matching errors, this paper proves that only the gradient component affects reverse marginal Fokker-Planck dynamics while the solenoidal component is structurally invisible, thereby deriving a strictly tighter KL divergence upper bound and a sample-free dual Sobolev estimator that correlates substantially better with image generation quality (FID).

## Background & Motivation
Denoising Score Matching (DSM) is the foundational training paradigm for modern score-based diffusion models, learning the reverse generative process by minimizing the time-integrated $L^2$ error between the parameterized score network and the true marginal score. Almost all existing theoretical convergence guarantees, minimax optimality analyses, and loss reweighting schemes rely on the classical Girsanov-based upper bound, which controls the Kullback-Leibler (KL) divergence between the target and learned distributions via the full $L^2$ score error. Consequently, the community has largely treated the full $L^2$ score error as the intrinsic measure of generative distribution quality, sparking ongoing debates over whether score networks should be explicitly constrained to represent conservative (gradient) vector fields.

However, this conventional view overlooks a fundamental geometric blind spot: within the space of vector fields parameterized by unconstrained neural networks (such as standard U-Nets and Transformers), a learned diffusion model can incur an arbitrarily large $L^2$ score error while recovering the target data distribution with zero discrepancy. The core tension lies in the mismatch between path-space and marginal-space dynamics: standard Girsanov analyses measure discrepancy between stochastic processes over entire trajectories in path space, whereas generative sampling quality depends exclusively on the marginal distributions of the reverse process. Examining the backward Fokker-Planck partial differential equation (PDE) governing marginal densities reveals that the score estimation error enters solely through a weighted divergence operator, which automatically filters out any perturbation satisfying a weighted divergence-free condition.

To resolve this tension and isolate the exact error components governing sampling quality, this paper takes a differential-geometric and PDE perspective to orthogonally decompose the score error field. **Core idea: decompose the score matching error via a weighted Helmholtz-Hodge decomposition into a mass-transporting observable gradient component and a locally mass-preserving invisible solenoidal component, prove that only the gradient component governs marginal convergence to establish a tighter KL upper bound, and train a scalar critic via an $H^{-1}$ dual variational identity to unbiasedly estimate this observable error.**

## Method

### Overall Architecture
The paper establishes an end-to-end theoretical and diagnostic framework spanning geometric error decomposition, sharpened distributional divergence bounds, and tractable variational estimation. Given a frozen pre-trained or in-training diffusion score network, the framework first orthogonally decomposes the score estimation error in the weighted $L^2(p_s^\star)$ space into an observable gradient component and an invisible solenoidal component via a weighted Helmholtz-Hodge decomposition. Second, leveraging the filtering property of the backward Fokker-Planck equation on divergence-free fields, it proves an impossibility theorem against lower bounds based on full $L^2$ error and eliminates path-space slack to establish an endpoint KL divergence upper bound that depends exclusively on the gradient component. Finally, combining a dual Sobolev ($H^{-1}$) variational identity with the denoising score matching residual, it estimates the observable gradient error energy using a lightweight scalar potential network without solving high-dimensional elliptic PDEs or running reverse-time SDE sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen Score Network & Noised Samples<br/>Define Score Error Field"] --> B["Weighted Helmholtz-Hodge Decomposition<br/>Separate Gradient & Solenoidal Components"]
    B -->|Filter out divergence-free fields| C["Observable Gradient KL Upper Bound<br/>Via Marginal Fokker-Planck Dynamics"]
    C --> D["Dual Sobolev Variational Estimator<br/>Optimize Scalar Critic with DSM Residual"]
    D --> E["Output Observable Gradient Error Energy<br/>Diagnose Generative Sampling Quality"]
```

### Key Designs

**1. Weighted Helmholtz-Hodge Decomposition: Separating Mass-Transporting Gradients from Invisible Solenoidal Fields**

At reverse diffusion time $s \in [t_0, T]$, let $\mathbf{e}_s(\mathbf{x}) = \mathbf{s}_\theta(\mathbf{x}, s) - \nabla_{\mathbf{x}} \log p_s^\star(\mathbf{x})$ denote the score estimation error field. The backward Fokker-Planck equations governing the true marginal density $p_s^\star$ and learned marginal density $\hat{p}_s$ dictate that $\mathbf{e}_s$ influences marginal density evolution exclusively through the weighted divergence term $\nabla \cdot (p_s^\star \mathbf{e}_s)$. To formalize this invariance, the paper introduces an orthogonal decomposition in the weighted Hilbert space $L^2(p_s^\star; \mathbb{R}^d)$: defining the gradient subspace $\mathcal{G}_s := \mathrm{cl}(\{\nabla \varphi : \varphi \in C_c^\infty(\mathbb{R}^d)\})$ as the $L^2(p_s^\star)$-closure of smooth compactly supported test function gradients, integration by parts implies that its orthogonal complement $\mathcal{G}_s^\perp$ consists precisely of weighted divergence-free (solenoidal) vector fields satisfying $\nabla \cdot (p_s^\star \mathbf{w}_s) = 0$. Every score error field thus admits a unique orthogonal decomposition:

$$\mathbf{e}_s = \Pi_{\mathcal{G}_s}\mathbf{e}_s + \Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s \in \mathcal{G}_s \oplus \mathcal{G}_s^\perp$$

Here, the observable gradient component $\mathbf{e}_{\mathrm{obs},s} := \Pi_{\mathcal{G}_s}\mathbf{e}_s$ transports probability mass across space and alters the marginal density, whereas the invisible solenoidal component $\mathbf{e}_{\mathrm{inv},s} := \Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s$ induces locally mass-preserving rotational flows along iso-density contours such that $\nabla \cdot (p_s^\star \mathbf{e}_s) = \nabla \cdot (p_s^\star \Pi_{\mathcal{G}_s}\mathbf{e}_s)$. This directly yields the Observable Score-Error Principle (Theorem 3.1): if the error is purely solenoidal ($\Pi_{\mathcal{G}_s}\mathbf{e}_s \equiv 0$ while $\Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s \not\equiv 0$), the learned marginals perfectly match the target marginals ($\hat{p}_s = p_s^\star$) regardless of how large the full $L^2$ error is; conversely, no strictly increasing function vanishing at zero can uniformly lower-bound any valid distributional divergence in terms of the full $L^2$ score error alone.

**2. Observable Gradient KL Upper Bound: Eliminating Solenoidal Slack in Path-Space Girsanov Analysis**

Because solenoidal errors are structurally invisible to marginal distributions, the classical full-$L^2$ KL bound suffers from severe slack whenever unconstrained neural networks produce non-conservative residuals. Starting directly from the time derivative of the relative entropy $\mathrm{KL}(p_s^\star \| \hat{p}_s)$ along the reverse marginal flow, Lemma A.1 establishes a dissipation identity where the rate of change is governed by negative relative Fisher information plus the inner product $\int (\mathbf{e}_s \cdot \nabla \log r_s) p_s^\star \mathrm{d}\mathbf{x}$ with the log density ratio $r_s = p_s^\star / \hat{p}_s$. Because $\nabla \log r_s$ is itself a gradient field in $\mathcal{G}_s$, its $L^2(p_s^\star)$ inner product with the orthogonal solenoidal component $\Pi_{\mathcal{G}_s^\perp}\mathbf{e}_s$ vanishes identically. Applying the Cauchy-Schwarz and Young inequalities to absorb the Fisher information term and integrating backward from $T$ to $t_0$ yields a strictly sharper endpoint KL upper bound (Theorem 3.2):

$$\mathrm{KL}(p_{t_0}^\star \,\|\, \hat{p}_{t_0}) \leq \frac{1}{2}\int_{t_0}^{T}\sigma_{s}^{2}\,\|\Pi_{\mathcal{G}_{s}}\mathbf{e}_{s}\|_{L^{2}(p^{\star}_{s})}^{2}\,\mathrm{d}s$$

Furthermore, Appendix B reconciles this marginal PDE derivation with classical stochastic calculus: by constructing a marginally equivalent representative reverse SDE whose drift retains only the observable error $\sigma_s^2 \Pi_{\mathcal{G}_s}\mathbf{e}_s$ (sharing identical marginals $p_s^\star$ with the true reverse SDE at all times) and applying Girsanov's theorem between this representative and the learned process, one recovers the exact same projected bound. This proves that the looseness of standard Girsanov bounds is the direct cost of measuring discrepancy on raw path-space laws rather than marginal-equivalent laws. In optimal transport terms (Appendix C), $\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_{L^2(p_s^\star)}^2$ is precisely the squared Wasserstein-2 tangent norm on the Otto manifold—the minimum kinetic energy required to generate the infinitesimal density perturbation $-\nabla \cdot (p_s^\star \mathbf{e}_s)$.

**3. Dual Sobolev Variational Estimator: Sample-Free Observable Error Computation via $H^{-1}$ Duality and DSM Residuals**

Explicitly computing the orthogonal projection $\Pi_{\mathcal{G}_s}\mathbf{e}_s$ in high-dimensional image spaces requires solving the weighted elliptic Poisson PDE $\nabla \cdot (p_s^\star \mathbf{v}_s) = \nabla \cdot (p_s^\star \mathbf{e}_s)$, which is computationally intractable due to the curse of dimensionality. To bypass explicit projection, Proposition 4.1 characterizes $\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_{L^2(p_s^\star)}^2$ as the minimum $L^2(p_s^\star)$ energy among all admissible vector fields sharing the same weighted divergence, which coincides with the squared dual Sobolev norm $\|\nabla \cdot (p_s^\star \mathbf{e}_s)\|_{H^{-1}(p_s^\star)}^2$. Invoking the Legendre-Fenchel dual characterization of the $H^{-1}(p_s^\star)$ norm and integrating by parts transforms the projection norm into an unconstrained supremum over smooth scalar test functions $\varphi$: $\sup_\varphi \{2\mathbb{E}_{p_s^\star}[\nabla\varphi \cdot \mathbf{e}_s] - \mathbb{E}_{p_s^\star}[\|\nabla\varphi\|_2^2]\}$. To eliminate the unknown true score $\nabla \log p_s^\star$ inside $\mathbf{e}_s$, the method exploits the conditional score identity of variance-preserving (VP) diffusion, substituting the unbiased denoising residual $\mathbf{r}_\theta(\mathbf{X}_s, s) = \mathbf{s}_\theta(\mathbf{X}_s, s) + (\mathbf{X}_s - \alpha(s)\mathbf{X}_0)/\sigma(s)^2$ for $\mathbf{e}_s$ and training a scalar critic network $\varphi_\psi(\mathbf{x}, s)$ to maximize the empirical objective:

$$\widehat{\mathcal{J}}(\psi) := \mathbb{E}_{s\sim\nu}\,\mathbb{E}_{\mathbf{X}_{0},\boldsymbol{\varepsilon}}\Big[2\,\nabla_{\mathbf{x}}\varphi_{\psi}(\mathbf{X}_{s},s)\cdot\mathbf{r}_{\theta}(\mathbf{X}_{s},s)-\|\nabla_{\mathbf{x}}\varphi_{\psi}(\mathbf{X}_{s},s)\|_{2}^{2}\Big]$$

where $\mathbf{X}_s = \alpha(s)\mathbf{X}_0 + \sigma(s)\boldsymbol{\varepsilon}$. At convergence and at the population level, $\widehat{\mathcal{L}}_{\mathrm{obs}} = \sup_\psi \widehat{\mathcal{J}}(\psi)$ recovers the time-averaged observable gradient error energy, while the solenoidal energy is obtained via Pythagoras' theorem as $\max(\|\mathbf{e}_s\|^2 - \|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|^2, 0)$. Because this procedure relies solely on forward-noised training samples, it completely avoids expensive reverse-SDE sampling and domain-specific feature extractors.

### Loss & Training
The proposed estimator $\widehat{\mathcal{L}}_{\mathrm{obs}}$ operates as a post-hoc or periodic training-time **diagnostic**, fully decoupled from the DSM optimization of the score network $\mathbf{s}_\theta$. During diagnostic evaluation, the score network parameters $\theta$ are kept frozen, and a scalar critic potential $\varphi_\psi$—implemented as a narrower encoder-decoder U-Net mirroring the score architecture with a scalar output—is optimized via gradient ascent on $\widehat{\mathcal{J}}(\psi)$ using automatic differentiation to obtain $\nabla_{\mathbf{x}}\varphi_\psi(\mathbf{X}_s, s)$ (trained with Adam, learning rate $10^{-3}$ cosine-decayed to $10^{-5}$, gradient clipping at $1.0$; 1,500 steps on Fashion-MNIST and 4,000 steps averaged over 3 independent restarts on CIFAR-10). The final estimate $\widehat{\mathcal{L}}_{\mathrm{obs}}$ is evaluated on a held-out validation batch without updating $\psi$, taking only a few minutes on a single GPU (adding roughly 5%–10% overhead to standard training).

## Key Experimental Results

### Main Results
The authors train standard VP-SDE diffusion models across multiple U-Net capacity tiers (controlled via base channel multiplier $c$ and residual depth $n_{\mathrm{res}}$) on Fashion-MNIST and CIFAR-10, evaluating 20 checkpoints along the training trajectory across 5 random seeds. They compare the Spearman rank correlation $\rho$ between generative sample quality (measured by FID) and either the full score error $\mathcal{E}_{\mathrm{full}} = \mathbb{E}[\|\mathbf{e}_s\|_2^2]$ or the observable gradient component $\mathcal{E}_{\mathrm{grad}} = \mathbb{E}[\|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|_2^2]$.

**Table 1: Spearman rank correlation between FID and score error components across model capacities on Fashion-MNIST and CIFAR-10 (Mean ± Std over 5 seeds)**

| Dataset | Capacity Config | Params | $\rho(\mathrm{FID}, \mathcal{E}_{\mathrm{full}})$ (Full $L^2$) | $\rho(\mathrm{FID}, \mathcal{E}_{\mathrm{grad}})$ (Ours, Gradient) | Gain |
|---------|-----------------|--------|------------------------------------------------|----------------------------------------------------|------|
| Fashion-MNIST | Tiny ($c=32, n_{\mathrm{res}}=1$) | 0.7M | $0.76 \pm 0.11$ | **$0.97 \pm 0.03$** | $+0.21$ |
| Fashion-MNIST | Small ($c=48, n_{\mathrm{res}}=2$) | 2.0M | $0.89 \pm 0.01$ | **$0.96 \pm 0.01$** | $+0.07$ |
| Fashion-MNIST | Full ($c=64, n_{\mathrm{res}}=2$) | 3.6M | $0.94 \pm 0.03$ | **$0.97 \pm 0.01$** | $+0.03$ |
| CIFAR-10 | $\mathrm{ch}=32$ | 2.0M | $0.77 \pm 0.13$ | **$0.95 \pm 0.04$** | $+0.18$ |
| CIFAR-10 | $\mathrm{ch}=64$ | 6.0M | $0.79 \pm 0.06$ | **$0.96 \pm 0.01$** | $+0.17$ |
| CIFAR-10 | $\mathrm{ch}=96$ | 12.6M | $0.85 \pm 0.03$ | **$0.98 \pm 0.02$** | $+0.13$ |
| CIFAR-10 | $\mathrm{ch}=128$ | 21.5M | $0.78 \pm 0.03$ | **$0.98 \pm 0.01$** | $+0.20$ |

### Ablation Study
The paper conducts three sets of mechanism verifications and ablations: (1) synthetic 2D Gaussian mixture experiments constructing equal-energy error fields with pure solenoidal vs. pure gradient geometry (Figure 1); (2) tracking training dynamics of gradient vs. solenoidal components and their resulting KL upper bounds (Figures 3–5); and (3) critic capacity and optimization step ablations to rule out critic underfitting (Appendix D.1 & D.3).

**Table 2: Summary of geometric perturbation verification, training dynamics, and critic suboptimality ablations**

| Config / Experiment | Metric / Comparison | Quantitative Outcome | Note / Conclusion |
|---------------------|---------------------|----------------------|-------------------|
| Synthetic 2D Perturbation (Fig. 1) | Purely solenoidal error ($\|\mathbf{e}\|_{L^2}^2 \approx 51, \Pi_{\mathcal{G}}\mathbf{e}=0$) | Generated distribution matches error-free target exactly | Confirms solenoidal errors are structurally invisible to marginals |
| Synthetic 2D Perturbation (Fig. 1) | Purely gradient error ($\|\mathbf{e}\|_{L^2}^2 \approx 51, \Pi_{\mathcal{G}^\perp}\mathbf{e}=0$) | Severe mode dropping and centroid displacement | Only the gradient component degrades marginal sample quality |
| CIFAR-10 Training Dynamics (Fig. 3) | Gradient vs. Solenoidal error trajectory | Gradient drops by **~2 orders of magnitude**; solenoidal rises early then plateaus | DSM reduces observable error but leaves a flat solenoidal floor |
| Fashion-MNIST KL Bounds (Fig. 4–5) | Standard Girsanov bound vs. Theorem 3.2 bound | Girsanov saturates at solenoidal floor; Ours drops by **>3 orders of magnitude** | Standard bound suffers from a massive inobservability gap |
| Critic Suboptimality Control (Fashion-MNIST) | 3× steps (4,500) + 2× width ($c=48$) vs. default (1,500 steps, $c=24$) | Gradient curve stays within the interquartile band of default critic | Confirms solenoidal plateau is genuine, not critic underfitting |
| Critic Suboptimality Control (CIFAR-10) | 3× steps (12,000) + 2× width ($c=192$) vs. default (4,000 steps, $c=96$) | Curves and log-scale solenoidal plateau remain unchanged | Validates convergence of the dual Sobolev estimator at standard budget |

### Key Findings
- **Standard DSM training exhibits a pervasive "Inobservability Gap"**: Across all model capacities on both CIFAR-10 and Fashion-MNIST, DSM reduces the observable gradient error by 2 to 3+ orders of magnitude, whereas the invisible solenoidal component rises slightly early in training and then plateaus, eventually dominating the total residual $L^2$ error. Consequently, the classical Girsanov KL bound saturates early at the solenoidal floor, while the proposed projected bound continues to decrease in lockstep with actual sample quality.
- **The observable gradient diagnostic is substantially more reliable across capacity extremes**: Across all nine (capacity, seed) combinations on Fashion-MNIST, $\rho(\mathrm{FID}, \mathcal{E}_{\mathrm{grad}})$ stays tightly within $[0.93, 0.99]$, whereas full-error correlation drops as low as $0.65$. On CIFAR-10, even at the largest capacity ($\mathrm{ch}=128$, 21.5M parameters), full-error correlation degrades to $0.78$ while gradient-component correlation remains at $0.98$.
- **Resolving the conservativity debate in score-based modeling**: Unconstrained architectures indeed accumulate substantial non-conservative (solenoidal) errors, but because these errors are filtered out by the backward Fokker-Planck divergence operator, explicitly penalizing non-conservativity (e.g., via Jacobian symmetrization) does not directly improve generated marginals unless it indirectly aids gradient-component optimization.

## Highlights & Insights
- **A crisp geometric "aha" moment (Path-Space vs. Marginal-Space)**: The paper's most compelling insight is explaining *why* Girsanov bounds are loose: Girsanov's theorem measures KL divergence between path laws (where rotational drift perturbations alter particle trajectories and inflate path-space KL), whereas generative modeling only cares about endpoint marginals (where rotating particles along iso-density contours leaves macroscopic density unchanged). Framing this through the weighted Helmholtz-Hodge decomposition makes both the impossibility theorem and the projected upper bound immediately intuitive.
- **Bypassing high-dimensional PDEs via $H^{-1}$ Sobolev duality**: Direct Helmholtz-Hodge projection requires solving a high-dimensional elliptic Poisson equation, which is intractable for images. By equating the projection norm to the minimum kinetic energy admissible field and invoking the dual $H^{-1}(p_s^\star)$ variational identity alongside the DSM conditional score trick, the authors turn an intractable PDE into a simple unconstrained maximization over a scalar neural network—requiring neither true scores, reverse SDE sampling, nor spatial grids.
- **Broad transferability to continuous-time generative frameworks**: The paradigm of "identifying operator null-spaces in continuity/Fokker-Planck equations and measuring active tangent-space errors via $H^{-1}$ dual critics" transfers directly to Flow Matching, Stochastic Interpolants, and Schrödinger Bridges, where learned velocity fields also suffer from divergence-free rotational residuals that do not affect marginal transport.

## Limitations & Future Work
- **Path-integrated instantaneous gradient errors vs. endpoint accumulation**: While Theorem 3.2 removes instantaneous solenoidal errors at each time $s$, it still integrates instantaneous gradient norms $\int_{t_0}^T \sigma_s^2 \|\Pi_{\mathcal{G}_s}\mathbf{e}_s\|^2 \mathrm{d}s$ along the trajectory. Because Brownian diffusion in the reverse SDE smooths out perturbations over time, some gradient errors injected at time $s$ dissipate before reaching $t_0$ while others amplify; characterizing strict *endpoint observability* remains an open theoretical problem.
- **Lower-bound nature and computational overhead of finite-capacity critics**: Because $\widehat{\mathcal{L}}_{\mathrm{obs}}$ is defined as a supremum over the critic $\varphi_\psi$, any finite-capacity or finitely-optimized critic yields a lower bound on the true gradient error norm rather than a guaranteed upper bound, and fitting a fresh critic for several thousand steps per checkpoint introduces a 5%–10% computational overhead.
- **Min-max instability if used directly as a training objective**: Currently, the estimator is used strictly as a post-hoc or periodic diagnostic with a frozen score network. Extending it into an active training loss to guide score networks toward observable directions would introduce adversarial min-max dynamics where critic estimation errors could contaminate the score training signal.

## Related Work & Insights
- **vs Classical Path-Space Girsanov Convergence Bounds (Chen et al., ICLR 2023; Benton et al., ICLR 2024)**: Classical analyses apply Girsanov's theorem directly between the true and learned reverse processes, bounding KL divergence by the full $L^2$ score error; this paper applies Girsanov to a marginally equivalent representative process stripped of solenoidal drift, proving a strictly tighter upper bound and showing that full $L^2$ error cannot lower-bound any distributional divergence.
- **vs Helmholtz Decomposition of Score Fields and Gauge Freedom (Horvat & Pfister, ICLR 2024; Vuong et al., TMLR 2025)**: Prior works applied orthogonal decompositions to the *score field itself* to study gauge freedom and exact density estimation; this paper instead applies the weighted Helmholtz-Hodge decomposition to the *score estimation error field $\mathbf{e}_s$* in the approximate regime, deriving quantitative KL bounds on sampling quality and a tractable $H^{-1}$ neural estimator.
- **vs Conservative Score Parameterizations and Jacobian Symmetrization Penalties (Salimans & Ho, 2021; Chao et al., ICML 2023)**: Previous empirical studies reached conflicting conclusions on whether constraining score networks to be conservative gradients improves generation; this paper clarifies geometrically that the solenoidal error targeted by such constraints is invisible to marginal Fokker-Planck dynamics, explaining why removing it does not inherently guarantee better marginals.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces weighted Helmholtz-Hodge decomposition and $H^{-1}$ Sobolev duality to diffusion error analysis, exposing the exact geometric gap between path-space and marginal-space dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐ Thoroughly validates error decomposition dynamics, FID rank correlations, and critic capacity ablations across synthetic 2D, Fashion-MNIST, and CIFAR-10 setups, though scaling to higher-resolution benchmarks would further strengthen the empirical scope.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition that seamlessly bridges PDE dynamics, stochastic calculus (Girsanov), and optimal transport (Otto manifold) with intuitive visual examples.
- Value: ⭐⭐⭐⭐⭐ Challenges the foundational dogma that full $L^2$ score error governs diffusion sampling quality, offering both a sharper theoretical toolkit and a practical sample-free diagnostic.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Visual Diffusion Models are Geometric Solvers](../../CVPR2026/image_generation/visual_diffusion_models_are_geometric_solvers.md)
- [\[ICML 2026\] Alignment-Guided Score Matching for Text-to-Image Alignment in Diffusion Models](../../ICML2026/image_generation/alignment-guided_score_matching_for_text-to-image_alignment_in_diffusion_models.md)
- [\[ICML 2025\] Tree-Sliced Wasserstein Distance: A Geometric Perspective](../../ICML2025/image_generation/tree-sliced_wasserstein_distance_a_geometric_perspective.md)
- [\[NeurIPS 2026\] How Diffusion Models Memorize](how_diffusion_models_memorize.md)
- [\[NeurIPS 2026\] Efficient Adjoint Matching for Fine-tuning Diffusion Models](efficient_adjoint_matching_for_fine-tuning_diffusion_models.md)

</div>

<!-- RELATED:END -->
