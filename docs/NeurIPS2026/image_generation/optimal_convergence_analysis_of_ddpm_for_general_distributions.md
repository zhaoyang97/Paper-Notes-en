---
title: >-
  [Paper Note] Optimal Convergence Analysis of DDPM for General Distributions
description: >-
  [NeurIPS 2026][image_generation][Diffusion Models] Establishes near-optimal convergence bounds for DDPM under non-uniform Lipschitz conditions, matching DDIM's sqrt(d) dimension dependence.
tags:
  - NeurIPS 2026
  - image_generation
  - Diffusion Models
  - DDPM
  - Convergence Analysis
date: 2026-10-26
content_hash: 825035b4e10299db
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/) for clean math rendering, diagrams, and cross-venue search.

# Optimal Convergence Analysis of DDPM for General Distributions

**Conference**: NeurIPS 2026  
**arXiv**: [2510.27562](https://arxiv.org/abs/2510.27562)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, DDPM, Convergence Analysis, Non-uniform Lipschitz, Optimal Dimension Dependence  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/](https://en.papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/)  

## TL;DR
This paper establishes a sharp convergence theory for the DDPM sampler under a relaxed non-uniform Lipschitz condition, proving a total variation convergence rate of $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$ (which reaches $\widetilde{O}(\frac{\sqrt{d}}{T})$ for common distributions where $L \le \mathrm{poly}(\log(dT))$), demonstrating for the first time that DDPM achieves the same $\sqrt{d}$ dimension dependence as deterministic DDIM alongside matching theoretical lower bounds.

## Background & Motivation
Score-based diffusion models have emerged as a cornerstone generative paradigm, achieving unprecedented empirical success across visual synthesis, audio processing, and multimodal generation. Within this framework, two seminal sampler archetypes dominate the landscape: the stochastic Denoising Diffusion Probabilistic Model (DDPM; Ho et al., 2020), which discretizes reverse stochastic differential equations by continually injecting Gaussian perturbations, and the deterministic Denoising Diffusion Implicit Model (DDIM; Song et al., 2021), which traverses probability flow ordinary differential equations. Despite widespread deployment, theoretical convergence guarantees for the discrete-time DDPM sampler have severely lagged behind practical realities. The prevailing state-of-the-art upper bound for DDPM in total variation (TV) distance suffered from an $\widetilde{O}(d/T)$ linear dependence on dimension (Li & Yan, 2024b), whereas DDIM variants had been shown to achieve $\widetilde{O}(\widetilde{L}^2\sqrt{d}/T)$ under global Lipschitz assumptions $\widetilde{L}$. This substantial discrepancy fostered an enduring perception in the literature that DDPM is inherently and intrinsically slower in high dimensions due to cumulative variance from its stochastic noise injections.

The fundamental tension behind this theoretical shortcoming lies in the mismatch between conventional mathematical assumptions and the actual geometric behavior of complex data distributions. Standard diffusion analyses routinely impose uniform global Lipschitz smoothness on the score functions—requiring $\|\nabla \bar{s}_\tau^\star(x)\|_{\mathsf{op}} \le \widetilde{L}$ uniformly for all $x \in \mathbb{R}^d$ across time. However, for multi-modal distributions such as Gaussian Mixture Models (GMMs) or distributions close to compact low-dimensional manifolds, the true score functions exhibit steep, singular gradients near the data manifold ($\tau \to 0$), driving the global Lipschitz constant to infinity ($\widetilde{L} = \infty$). Furthermore, existing proof techniques for stochastic samplers handled discretization errors via coarse Taylor approximations that decoupled score drift from the Gaussian perturbation covariance, artificially inflating the dimensional dependency over the ambient dimension $d$ (which typically scales from $10^4$ to $10^6$ in modern image synthesis).

This work resolves this impasse by introducing a time-scaled, high-probability non-uniform Lipschitz condition and constructing a continuous-discrete hybrid auxiliary reverse process whose marginals exactly track the forward diffusion chain. **Core idea: by parameterizing score smoothness via a noise-normalized non-uniform Lipschitz condition $\mathbb{P}(\tau\|\nabla \bar{s}_\tau^\star(\bar{X}_\tau)\|_{\mathsf{op}} \le L) \ge 1-d^{-4}$ and decoupling discretization errors through an exact marginal-preserving probability flow ODE auxiliary process, the analysis proves that DDPM achieves an optimal $\widetilde{O}(\sqrt{d}/T)$ TV convergence rate, perfectly matching DDIM's dimension dependence and attaining an asymptotically tight lower bound.**

## Method

### Overall Architecture
The core analytical objective is to tightly bound the statistical discrepancy (via total variation distance and Kullback-Leibler divergence) between the empirical distribution generated by the reverse chain $Y_T \sim \mathcal{N}(0, I_d) \to \cdots \to Y_1 \to Y_0$ and the forward noised marginal $p_{X_1}$ (which is negligibly close to the target distribution $p_{\mathsf{data}}$). Rather than analyzing the discrete Markov transitions in isolation, the authors introduce a continuous-time probability flow ODE interpolation that bridges consecutive discrete steps. By anchoring this interpolation with an exact Gaussian noise perturbation, the authors construct an auxiliary reverse process $\{\widehat{X}_t\}_{t=1}^T$ that matches the marginal distributions of the forward chain at every discrete checkpoint. Through the chain rule of KL divergence and Pinsker's inequality, the overall sampling discrepancy is neatly decomposed into initialization error, step-wise conditional mean discrepancy (discretization error), and score network estimation error.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Forward Noising Process X_0 ~ p_data to X_T"] --> B["Non-uniform Lipschitz Condition<br/>High-probability bound tau * ||nabla s_tau||_op <= L"]
    B --> C["Marginal-Preserving Auxiliary Process<br/>Probability Flow ODE drift + aligned Gaussian noise"]
    C --> D["Conditional Gaussian KL Decomposition<br/>Exact reduction to mean difference xi_{t-1} + score error"]
    D --> E["Exact Integral Identity & Covariance Analysis<br/>Converts discrete shift to score time-derivative integral"]
    E --> F["Matching Lower Bound KL >= c_low * d / T^2<br/>Confirms optimal sqrt(d) dependency and theoretical tightness"]
```

### Key Designs

**1. Non-uniform Lipschitz Condition: Moving Beyond Global Smoothness**

Prior theoretical frameworks heavily rely on global Lipschitz continuity, requiring $\|\nabla \bar{s}_\tau^\star(x)\|_{\mathsf{op}} \le \widetilde{L}$ uniformly for all $x \in \mathbb{R}^d$. This condition is violated by standard multimodal distributions such as Gaussian Mixture Models (where $\widetilde{L} = \infty$). This paper introduces a relaxed, noise-normalized non-uniform Lipschitz condition:

$$\mathbb{P}\left(\tau \|\nabla \bar{s}_\tau^\star(\bar{X}_\tau)\|_{\mathsf{op}} \le L\right) \ge 1 - \frac{1}{d^4}$$

This definition introduces two pivotal relaxations: first, it requires only a high-probability bound under the forward diffusion measure, discarding pathological tail events; second, it scales the operator norm by the diffusion noise variance $\tau \in (0, 1)$, naturally permitting the physical score gradient $\|\nabla \bar{s}_\tau^\star(\bar{X}_\tau)\|_{\mathsf{op}}$ to explode at an $O(L/\tau)$ rate as $\tau \to 0$ near clean data. The authors prove that this condition holds with $L = 1$ for single Gaussian distributions, $L \lesssim \log(d)\log(H)$ for $H$-component Gaussian Mixture Models, and $L \lesssim \log d$ for independent coordinate distributions. Consequently, for broad practical target distributions, $L \le \mathrm{poly}(\log(dT))$, ensuring the constant remains negligible even in massive dimensional spaces.

**2. Marginal-Preserving Auxiliary Reverse Process: Eliminating Covariance Mismatch**

Directly bounding the divergence between the discrete DDPM update and the forward SDE path historically introduced persistent covariance cross-terms that inflated dimension scaling. To bypass this, the authors design an auxiliary reverse process $\{\widehat{X}_t\}_{t=1}^T$. Utilizing the deterministic probability flow ODE operator $\mathrm{d}\frac{x_\tau}{\sqrt{1-\tau}} = -\frac{\bar{s}_\tau^\star(x_\tau)}{2(1-\tau)^{3/2}}\mathrm{d}\tau$ denoted by $\Phi_{\tau_1 \to \tau_2}(x)$, the process initializes at $\widehat{X}_T \sim p_{X_T}$ and steps backward via:

$$\widehat{X}_{t-1} = \frac{\sqrt{\overline{\alpha}_{t-1}}}{\sqrt{1-\widehat{\tau}_{T-t+2}}} \Phi_{\tau_{T-t+1} \to \widehat{\tau}_{T-t+2}}(\widehat{X}_t) + \frac{\sigma_t}{\sqrt{\alpha_t}} Z_t$$

with intermediate checkpoint $\widehat{\tau}_{T-t+2} = 1 - \frac{\overline{\alpha}_t}{2\alpha_t - 1}$ and i.i.d. Gaussian noise $Z_t \sim \mathcal{N}(0, I_d)$. In Lemma 1, the authors establish via induction that $\widehat{X}_t \stackrel{\rm d}{=} X_t$ holds identically for all $1 \le t \le T$. Because both $\widehat{X}_{t-1} \mid \widehat{X}_t = x_t$ and the true DDPM update $Y_{t-1} \mid Y_t = x_t$ are conditionally Gaussian with identical covariance $\frac{\sigma_t^2}{\alpha_t} I_d$, their conditional KL divergence collapses strictly to the Euclidean norm of their mean vector difference, entirely neutralizing stochastic covariance drift.

**3. Exact Integral Representation and Conditional Covariance Analysis: Taming Dimensional Blowup**

In controlling the mean discrepancy vector $\xi_{t-1}(x_t)$, conventional analyses suffered from $O(d)$ error accumulation through coarse step approximations. The authors circumvent this by expressing the discrete drift $\eta_t s_t^\star(x)$ via an exact integral identity:

$$\eta_t s_t^\star(x) = \sqrt{\overline{\alpha}_t} \int_{\widetilde{\tau}_{T-t+2}}^{\tau_{T-t+1}} \frac{\sqrt{\tau_{T-t+1}}\bar{s}_{\tau_{T-t+1}}^\star(x)}{2(1-\tau)^{3/2}\tau^{1/2}} \mathrm{d}\tau$$

where $\widetilde{\tau}_{T-t+2} = 1 - \frac{\overline{\alpha}_{t-1}(1-\overline{\alpha}_t)}{\overline{\alpha}_{t-1}(1-\alpha_t) + \alpha_t(1-\overline{\alpha}_{t-1})}$. By the fundamental theorem of calculus, the discretization gap $\xi_{t-1}(x_t)$ translates into an integral of the time derivative $\frac{\partial \sqrt{\tau}\bar{s}_\tau^\star(x_\tau)}{\partial \tau}$. Unfolding this derivative links the error directly to the conditional noise covariance $\Sigma_\tau(x) = \mathsf{Cov}(Z \mid \sqrt{1-\tau}X_0 + \sqrt{\tau}Z = x) = \tau \nabla \bar{s}_\tau^\star(x) + I_d$. The authors demonstrate that the cumulative operator norm of this covariance satisfies:

$$\sum_{t=2}^T \frac{\overline{\alpha}_t}{1-\overline{\alpha}_t} \int_{\widetilde{\tau}_{T-t+2}}^{\tau_{T-t+1}} \frac{\mathbb{E}_{x_\tau \sim \bar{X}_\tau}\|\Sigma_\tau(x_\tau)\|_{\mathsf{op}}^2}{(1-\tau)^2}\mathrm{d}\tau \lesssim \min\{L^2, d\} \log T$$

When $L < \sqrt{d}$, the bound scales with $L^2$; in the unconstrained limit ($L = \infty$), trace identities bound the accumulation by $d$. Summing across all $T$ iterations yields a total KL divergence of order $O(d \min\{L^2, d\} / T^2)$, which translates via Pinsker's inequality into the tight $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$ TV rate.

**4. Asymptotically Tight Theoretical Lower Bound: Establishing Optimality**

To prove that the $\sqrt{d}/T$ rate cannot be improved, the authors derive an explicit lower bound on oracle DDPM sampling for an isotropic Gaussian target $p_{\mathsf{data}} = \mathcal{N}(0, \lambda I_d)$ with $\lambda \ge 2$. Under oracle scores $s_t^\star(x) = -x / \lambda_t$, each DDPM reverse iterate $Y_t$ remains strictly zero-mean Gaussian with variance scalar $\widehat{\lambda}_t$. By unrolling the non-linear backward variance recursion, the authors show that the relative variance error at the final step satisfies $|\frac{\widehat{\lambda}_1}{\lambda_1} - 1| \ge \frac{C}{T}$. Evaluating the closed-form Gaussian KL divergence yields:

$$\mathsf{KL}(p_{X_1} \| p_{Y_1}) \ge \frac{c_{\mathsf{low}} d}{T^2} \implies \mathsf{TV}(p_{X_1}, p_{Y_1}) \ge \Omega\left(\frac{\sqrt{d}}{T}\right)$$

This confirms that even on the simplest Gaussian distribution (where $L=1$), the $\sqrt{d}/T$ TV rate is fundamentally sharp and unavoidable for standard DDPM schedules, conclusively proving the optimality of the upper bound.

### Loss & Training
While the primary focus is reverse sampling, the theory accommodates practical neural score estimation errors through a time-weighted averaged $L_2$ error metric:

$$\varepsilon_{\mathsf{score}}^2 := \frac{1}{T}\sum_{t=1}^{T-1} (1-\overline{\alpha}_t) \mathbb{E}_{x_t \sim p_{X_t}}\left[\|s_t(x_t) - s_t^\star(x_t)\|_2^2\right]$$

Under the prescribed polynomial learning rate schedule (Eq. 10/11, where $\beta_1 = T^{-c_0}$ and $\overline{\alpha}_{t-1} - \overline{\alpha}_t \le \frac{c\log T}{T}\overline{\alpha}_t(1-\overline{\alpha}_t)$), the weighting factor $1-\overline{\alpha}_t$ is vanishingly small during early diffusion steps ($t \to 1$). Consequently, the sampler naturally tolerates significantly larger score estimation errors in high-frequency detail regions near clean data without degrading the final convergence rate.

## Key Experimental Results

### Main Results
The authors validate the theoretical convergence rates via synthetic experiments on a $d$-dimensional Gaussian target with diagonal covariance ($\sigma_i^2 \stackrel{\rm i.i.d.}{\sim} \mathrm{Unif}[0, 10]$) under oracle scores, and contrast their upper bounds against prior literature:

| Theoretical Work / Setting | Sampler Type | Primary Assumptions | TV Convergence Rate | KL Convergence Rate | Dimension Dependence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chen et al. (2024) | DDIM (ODE) | Global Lipschitz $\widetilde{L}$, 2nd moment | $\widetilde{O}\left(\frac{\widetilde{L}^2 \sqrt{d}}{T}\right)$ | - | $O(\sqrt{d})$ |
| Li & Yan (2024b) | DDPM (SDE) | Bounded 2nd moment, no smoothness | $\widetilde{O}\left(\frac{d}{T}\right)$ | - | $O(d)$ |
| Jain & Zhang (2025) | DDPM (SDE) | Bounded 2nd moment | - | $\widetilde{O}\left(\frac{d^2}{T^2}\right)$ | $O(d)$ (TV equivalent) |
| **Ours (Theorem 1, general $L$)** | **DDPM (SDE)** | **Non-uniform Lipschitz $L$** | $\widetilde{O}\left(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T}\right)$ | $\widetilde{O}\left(\frac{d\min\{L^2,d\}}{T^2}\right)$ | **$O(\sqrt{d})$ (if $L \le \sqrt{d}$)** |
| **Ours (Common distributions/GMM)** | **DDPM (SDE)** | **$L \le \mathrm{poly}(\log(dT))$** | $\widetilde{O}\left(\frac{\sqrt{d}}{T}\right)$ | $\widetilde{O}\left(\frac{d}{T^2}\right)$ | **$\Theta(\sqrt{d})$ (Matches lower bound)** |
| **Ours (Unconstrained $L=\infty$)** | **DDPM (SDE)** | **Assumption 1 only** | $\widetilde{O}\left(\frac{d}{T}\right)$ | $\widetilde{O}\left(\frac{d^2}{T^2}\right)$ | $O(d)$ (Matches prior SOTA) |

### Ablation Study
The scaling behaviors with respect to iteration budget $T$ and ambient dimension $d$ are quantitatively verified by computing the exact closed-form KL divergence between $p_{X_1}$ and $p_{Y_1}$:

| Evaluation Setting | Variable Sweep Range | Controlled Parameter | Empirical Scaling Fit | Theoretical Prediction | Agreement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Iteration Scaling ($T$)** | $T \in [100, 10000]$ (log scale) | Fixed dimension $d = 100$ | $\mathrm{KL} \propto T^{-2.01} \log^2 T$ | $\Theta\left(\frac{d \log^4 T}{T^2}\right)$ | Exact match ($T^{-2}$ rate in KL) |
| **Dimension Scaling ($d$)** | $d \in [10, 1000]$ (log scale) | Fixed steps $T = 1000$ | $\mathrm{KL} \propto d^{0.99}$ | $\Theta\left(\frac{d \log^4 T}{T^2}\right)$ | Exact match (linear in $d$ for KL) |
| **Variance Schedulers (Lower Bound)**| 3 standard choices of $\sigma_t^2$ | $\lambda = 2.0, d = 50$ | $\mathrm{KL} \ge c_{\mathrm{low}} d/T^2$ | $\Omega(d/T^2)$ | Validated across all three schedulers |

### Key Findings
- When varying iteration budget $T$ from $100$ to $10000$ with $d=100$, the empirical KL divergence tightly traces the theoretical $O(\log^2 T / T^2)$ slope, validating the $O(1/T)$ TV convergence rate.
- Holding $T=1000$ fixed while scaling dimension $d$ from $10$ to $1000$ shows an exact linear growth in KL divergence, proving that TV distance scales strictly as $\sqrt{d}$, disproving the earlier theoretical claim of linear $d$ dependence.
- In comparing DDPM and DDIM, both samplers share an identical $\sqrt{d}$ dimension dependence, but DDPM enjoys a superior linear dependence on the mild non-uniform constant $L$, whereas DDIM incurs a quadratic dependence on the larger global constant $\widetilde{L}^2$. This demonstrates that DDIM's empirical speed advantage is not rooted in dimensional superiority.

## Highlights & Insights
- **Noise-normalized non-uniform smoothness**: Replacing rigid global Lipschitz constraints with a time-scaled, high-probability bound $\tau\|\nabla \bar{s}_\tau^\star(X_\tau)\|_{\mathsf{op}} \le L$ successfully accommodates realistic multimodal data such as GMMs while providing a realistic handle on score singularities near data manifolds.
- **Marginal-preserving auxiliary process**: Constructing an intermediate reverse process that marries deterministic probability flow ODE trajectories with discrete Gaussian noise injections ensures identical marginals ($\widehat{X}_t \stackrel{\rm d}{=} X_t$) across every step, reducing distribution divergence strictly to conditional mean discrepancy.
- **Dispelling the dimensional penalty myth**: The paper refutes the widespread intuition that stochastic noise injections inherently penalize DDPM in high dimensions, demonstrating that proper noise scheduling produces self-averaging error cancellation across reverse paths.

## Limitations & Future Work
- **Residual polylogarithmic factors**: The upper bound retains polylogarithmic terms ($O(\log^2 T)$ in TV and $O(\log^4 T)$ in KL), whereas empirical simulations exhibit negligible logarithmic overhead. Refining local concentration bounds could close this gap.
- **Restriction to specific learning rate schedules**: The proof framework relies on the polynomial schedule (Eq. 10) and specific variance choices $\sigma_t^2$; extending optimal convergence guarantees to arbitrary accelerated or adaptive step schedules remains open.
- **Unexploited low intrinsic dimensionality**: Real-world image distributions typically concentrate on low-dimensional submanifolds; extending this analysis to exploit intrinsic dimension rather than ambient dimension $d$ presents a promising theoretical frontier.

## Related Work & Insights
- **vs Li & Yan (2024b)**: Established the prior state-of-the-art TV bound of $\widetilde{O}(d/T)$ for DDPM under minimal assumptions; this paper improves the dimension scaling from $d$ to $\sqrt{d}$ via the non-uniform Lipschitz framework, while recovering the $O(d/T)$ rate as a special case when $L = \infty$.
- **vs Chen et al. (2024)**: Proved an $\widetilde{O}(\widetilde{L}^2\sqrt{d}/T)$ TV rate for DDIM relying on global Lipschitz continuity; this work demonstrates that DDPM matches DDIM's $\sqrt{d}$ dimension scaling while requiring only linear dependence on a substantially milder local constant $L$.
- **vs Jain & Zhang (2025)**: Established an $\widetilde{O}(d^2/T^2)$ KL divergence bound for DDPM under minimal assumptions; this work sharpens the KL convergence rate to $\widetilde{O}(d/T^2)$ and verifies its sharpness via a matching lower bound.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a longstanding dimensional gap for DDPM by introducing a well-motivated non-uniform smoothness framework.
- Experimental Thoroughness: ⭐⭐⭐⭐ Rigorously confirms the predicted $T^{-2}$ and linear $d$ scaling laws via exact closed-form KL computations on Gaussian targets.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, mathematically elegant, and rigorously structured with harmonious upper and lower bound proofs.
- Value: ⭐⭐⭐⭐⭐ Provides fundamental foundational insights into diffusion sampling theory and clarifies the theoretical parity between DDPM and DDIM.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Diffusion Models Are Statistically Optimal for Learning Low-Dimensional Multi-Modal Distributions](../../ICML2026/image_generation/diffusion_models_are_statistically_optimal_for_learning_low-dimensional_multi-mo.md)
- [\[ICML 2026\] Learning General Causal Structures with Hidden Dynamic Process for Climate Analysis](../../ICML2026/image_generation/learning_general_causal_structures_with_hidden_dynamic_process_for_climate_analy.md)
- [\[NeurIPS 2026\] Discrete Flow Matching: Convergence Guarantees Under Minimal Assumptions](https://en.papernotes.org/NeurIPS2026/image_generation/discrete_flow_matching_convergence_guarantees_under_minimal_assumptions/)
- [\[NeurIPS 2026\] Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)
- [\[ICLR 2026\] Multi-Subspace Multi-Modal Modeling for Diffusion Models: Estimation, Convergence and Mixture of Experts](../../ICLR2026/image_generation/multi-subspace_multi-modal_modeling_for_diffusion_models_estimation_convergence_.md)

</div>

<!-- RELATED:END -->
