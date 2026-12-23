---
title: >-
  [Paper Note] The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning
description: >-
  [NeurIPS 2026][Image Generation][Autonomous Diffusion] Reveals that noise-agnostic models perform Riemannian gradient flow on marginal energy and proves velocity parameterization provides structural stability by absorbing posterior uncertainty.
tags:
  - Image Generation
  - Image Generation
  - Autonomous Diffusion
  - Flow Matching
  - Riemannian Geometry
date: 2026-10-28
content_hash: 4beb460f6ea34e2d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning/) for clean math rendering, diagrams, and cross-venue search.

# The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.18428](https://arxiv.org/abs/2602.18428)  
**OpenReview**: [https://openreview.net/forum?id=YLJPbabQTH](https://openreview.net/forum?id=YLJPbabQTH)  
**Area**: Image Generation  
**Keywords**: Autonomous Generative Models, Diffusion Models, Marginal Energy, Riemannian Gradient Flow, Flow Matching  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning/](https://en.papernotes.org/NeurIPS2026/image_generation/the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning/)  

## TL;DR
This paper resolves the fundamental paradox of noise-agnostic diffusion models by showing they implicitly execute Riemannian gradient flow on a marginal energy landscape, proving that velocity-based parameterization guarantees sampling stability via bounded gain while noise-prediction models suffer catastrophic divergence through an amplified Jensen Gap.

## Background & Motivation
Standard diffusion probabilistic models and continuous flow matching architectures traditionally depend on explicit time conditioning, learning a dynamic vector field $f(u, t)$ conditioned on the noise schedule step $t$. Under this paradigm, the scalar $t$ tells the neural network the current level of noise corruption, directing the trajectory across scales from pure Gaussian noise down to the data manifold. Recently, autonomous generative models—such as Equilibrium Matching (EqM) and noise-blind diffusion—have challenged this foundational requirement by learning a single, time-invariant vector field $f(u)$ that operates entirely without explicit noise conditioning. While empirical findings and high-dimensional concentration arguments demonstrate that networks can infer noise scales directly from corrupted inputs, a fundamental theoretical paradox remained unaddressed: what global potential landscape is actually being traversed when noise level $t$ is treated as a latent variable, and why doesn't a time-invariant model destabilize near the data manifold where conditional score gradients naturally diverge?

The core tension lies in the singular geometry of the marginal data likelihood. When integrating over the prior distribution of noise levels, the marginal energy $E_{\text{marg}}(u) = -\log \int p(u|t)p(t)dt$ forms an infinitely deep potential well at the clean data support, causing the raw gradient norm to blow up as the state approaches clean data ($\lim_{u \to x_k} \|\nabla_u E_{\text{marg}}(u)\| = \infty$). If an autonomous neural network were merely attempting to approximate this divergent gradient, the resulting ODE trajectory would inevitably suffer catastrophic numerical stiffness and exploding velocities; yet in practice, velocity-based autonomous models achieve clean, high-fidelity image generation.

This paper resolves the paradox by bridging statistical physics and differential geometry. The authors prove that autonomous generation does not perform blind gradient descent on a singular landscape, but rather executes an implicit Riemannian gradient flow. Under an energy-aligned orthogonal decomposition, the learned field naturally incorporates a local conformal metric—the effective gradient gain—that perfectly counterbalances the manifold-normal singularity. Crucially, the authors demonstrate that numerical sampling stability is strictly governed by the model's parameterization: velocity-based targets possess a bounded unity gain that absorbs posterior uncertainty into a smooth geometric drift, whereas standard noise-prediction targets (such as in DDPM or DDIM) act as high-gain amplifiers of estimation errors driven by a non-vanishing Jensen Gap. **The core idea is to formalize autonomous diffusion dynamics as a preconditioned Riemannian gradient flow on marginal energy and prove that velocity parameterization is a mathematical necessity for stable noise-agnostic generation.**

## Method

### Overall Architecture
Under a unified affine schedule $u_t = a(t)x + b(t)\epsilon$, generative models optimize a linear target $r(x, \epsilon, t) = c(t)x + d(t)\epsilon$ via mean squared error. Autonomous models parameterize a time-invariant field $f^*(u)$, which by the law of iterated expectations corresponds to the posterior expectation over all noise levels: $f^*(u) = \mathbb{E}_{t|u}[f_t^*(u)]$. By integrating the marginal energy $E_{\text{marg}}(u) = -\log \int p(u|t)p(t)dt$ with generalized Tweedie identities, the static vector field is rigorously decomposed into natural gradient, transport correction, and linear drift components.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Noisy observation input u<br/>Without time conditioning t"] --> Deco["Energy-Aligned Decomposition of Autonomous Field"]
    Deco --> K1["1. Energy-Aligned Decomposition: Natural Gradient, Transport Covariance, and Linear Drift"]
    K1 --> K2["2. Local Conformal Preconditioning: Neutralizing the Manifold-Normal Singularity"]
    K2 --> Scen{"Posterior Concentration Regimes"}
    Scen -->|Global high dimension D>>d| Reg1["Regime I: Orthogonal Noise Spherical Shell Separation"]
    Scen -->|Near-manifold proximity u->X| Reg2["Regime II: Inverse-Gamma Kernel Weak Convergence to Delta Mass"]
    Reg1 --> K3["3. Unified Sampler Dynamics Stability: Velocity Bounded Gain vs Noise Jensen Gap"]
    Reg2 --> K3
    K3 --> Out["Stable Generative Trajectory & Data Manifold Attractor"]
```

### Key Designs

**1. Energy-Aligned Decomposition: Natural Gradient, Transport Covariance, and Linear Drift**

To explain what an autonomous network learns in the absence of explicit time inputs, the paper leverages the connection between the optimal conditional denoiser $D_t^*(u) = \mathbb{E}[x|u,t]$ and the conditional energy gradient $\nabla E_t(u) = -\nabla_u \log p(u|t) = \frac{u - a(t)D_t^*(u)}{b(t)^2}$. Substituting this into the optimal autonomous target $f^*(u) = \mathbb{E}_{t|u}\left[\frac{d(t)}{b(t)}u + \left(c(t) - \frac{d(t)a(t)}{b(t)}\right)D_t^*(u)\right]$ and applying the covariance identity $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y] + \text{Cov}(X,Y)$, the autonomous vector field decomposes into three distinct geometric forces:

$$f^*(u) = \bar{\lambda}(u) \nabla E_{\text{marg}}(u) + \mathbb{E}_{t|u}\left[(\lambda(t) - \bar{\lambda}(u))(\nabla E_t(u) - \nabla E_{\text{marg}}(u))\right] + \bar{c}_{\text{scale}}(u)u$$

where $\lambda(t) \triangleq \frac{b(t)}{a(t)}(d(t)a(t) - c(t)b(t))$ represents the effective gradient gain, $\bar{\lambda}(u) \triangleq \mathbb{E}_{t|u}[\lambda(t)]$ is its posterior expectation, and $\bar{c}_{\text{scale}}(u) \triangleq \mathbb{E}_{t|u}[c(t)/a(t)]$ defines the mean linear drift coefficient. This decomposition proves that an autonomous field is fundamentally driven by the natural gradient of the marginal energy landscape, augmented by a transport correction term arising from noise scale ambiguity and a global geometric dilation drift.

**2. Local Conformal Preconditioning: Neutralizing the Manifold-Normal Singularity**

To address the apparent contradiction between finite neural network outputs and the infinitely deep potential wells where raw gradients diverge ($\lim_{u \to x_k} \|\nabla_u E_{\text{marg}}(u)\| = \infty$), the paper reveals that autonomous fields implement Riemannian gradient flow. Under a conformal Riemannian metric tensor $G(u) = \bar{\lambda}(u)^{-1} I$, the gradient descent dynamics follow $\dot{u} = -G(u)^{-1} \nabla E_{\text{marg}}(u) = -\bar{\lambda}(u) \nabla E_{\text{marg}}(u)$. As the observation approaches the data support ($t \to 0, b(t) \to 0$), the raw energy gradient diverges at an $\mathcal{O}(1/b(t))$ rate. However, the effective gain $\lambda(t)$ vanishes simultaneously at an $\mathcal{O}(b(t))$ rate (or faster for equilibrium targets). This multiplicative cancellation serves as an exact conformal preconditioner, neutralizing the divergence and rendering the product bounded.

Furthermore, the authors prove that the transport correction covariance term vanishes in two asymptotic regimes:
1. **Regime I (Global Concentration in High Dimensions)**: When ambient dimension $D \gg 1$ and manifold dimension $d \ll D$, Gaussian noise concentrates in an infinitesimally thin spherical shell. The noise magnitude orthogonal to the data subspace dominates, rendering spherical shells of differing noise scales disjoint. As a result, the posterior $p(t|u)$ collapses to a Dirac delta centered at an implicit estimator $\hat{t}(u)$, driving the transport covariance to zero.
2. **Regime II (Local Concentration via Proximity)**: Even in lower dimensions, as an observation approaches the data support ($u \to \mathcal{X}$), the likelihood becomes dominated by the nearest data points. For discrete sets or smooth $d$-dimensional submanifolds with codimension $D-d > 2$, the marginal likelihood over noise variance $v = b(t)^2$ behaves as an Inverse-Gamma kernel with scale parameter $\beta = r^2/2$, where $r = \text{dist}(u, \mathcal{M})$. As distance $r \to 0$, the scale vanishes, causing $p(t|u)$ to converge weakly to $\delta(t)$ and forcing the transport correction term to zero.

**3. Unified Sampler Dynamics Stability: Velocity Bounded Gain vs Noise Jensen Gap**

To understand why autonomous models with bounded targets diverge during sampling under certain parameterizations, the authors analyze the ODE integration process: $\frac{du}{dt} = v_{\text{aut}}(u,t) \triangleq \mu(t)u + \nu(t)f^*(u)$. Comparing this with an ideal Oracle sampler $v_{\text{orc}}(u,t) = \mu(t)u + \nu(t)f_t^*(u)$ isolates the Drift Perturbation Error:

$$\Delta v(u,t) \triangleq \|v_{\text{aut}}(u,t) - v_{\text{orc}}(u,t)\| = |\nu(t)| \cdot \|f^*(u) - f_t^*(u)\|$$

This formulation reveals a decisive race condition between the parameterization's effective gain $\nu(t)$ and the estimation error $\|f^*(u) - f_t^*(u)\|$ as $t \to 0$:
- **Noise Prediction (DDPM/DDIM, target $\epsilon$)**: The effective gain behaves as $\nu(t) \approx \dot{b}(t)$. Factoring the estimation error reveals an irreducible "Jensen Gap": $|b(t)\mathbb{E}_{\tau|u}[1/b(\tau)] - 1| > 0$, caused by the strict convexity of $1/x$. Because $\frac{\dot{b}(t)}{b(t)} \sim \mathcal{O}(1/t)$ diverges near $t=0$, this singular prefactor acts as a high-gain error amplifier, causing the perturbation error to diverge ($\lim_{t \to 0} \Delta v_{\text{noise}} = \infty$) and resulting in complete structural failure.
- **Signal Prediction (EDM, target $x$)**: Although the gain has an even stronger polynomial divergence ($\nu(t) \propto 1/b(t)^2$), the conditional estimation error on discrete manifolds vanishes exponentially as $\exp(-\Delta^2 / 2b(t)^2)$. Exponential decay dominates polynomial divergence, producing asymptotic stability ($\lim_{t \to 0} \Delta v_{\text{signal}} = 0$).
- **Velocity Prediction (Flow Matching / EqM, target $v = \dot{u}$)**: The denominator satisfies $ad - bc = 1$, yielding a constant unity gain $\nu(t) = 1$. The Drift Perturbation Error matches the bounded velocity posterior deviation directly, without any dividing singularity. Posterior noise uncertainty is smoothly absorbed into an effective geometric drift, ensuring inherent structural stability.

### Loss & Training
The autonomous network is trained across all noise scales simultaneously using the standard unconditioned mean squared error:
$$\mathcal{L}(f) = \mathbb{E}_{x \sim p_{\text{data}}, \epsilon \sim \mathcal{N}(0, I), t \sim \mathcal{U}(0,1)} \left[ \|f(a(t)x + b(t)\epsilon) - (c(t)x + d(t)\epsilon)\|^2 \right]$$
All time-conditioning mechanisms—such as sinusoidal embeddings, Fourier positional features, and adaptive group/layer normalizations—are completely removed. Because the objective converges directly to the posterior mean $\mathbb{E}_{t|u}[f_t^*(u)]$, the network implicitly learns the preconditioned Riemannian vector field without requiring auxiliary regularization terms or explicit score matching estimators.

## Key Experimental Results

### Main Results
To validate whether the theoretical instability of autonomous noise prediction manifests in practice, the authors evaluated image generation across CIFAR-10, SVHN, and Fashion MNIST, comparing noise-conditioned baselines against autonomous counterparts.

| Model | Target Parameterization | Gain Singularity $\nu(t)$ | CIFAR-10 FID (w/o $t$) | Sampling Stability | Visual Artifacts |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **DDIM** | Noise ($\epsilon$) | Singular $\mathcal{O}(1/b(t))$ | 40.90 | Catastrophic Failure | Severe high-frequency noise & broken geometry |
| **DDPM Blind** | Noise ($\epsilon$) | Singular $\mathcal{O}(1/b(t))$ | >45.0 | Unstable | Heavy residual fog & scattered noise |
| **Flow Matching Blind** | Velocity ($v$) | Bounded ($\mathbf{1}$) | **2.61** | Highly Stable | Sharp, clear, matches conditioned quality |
| **uEDM** | Velocity/EqM ($v$) | Bounded ($\mathbf{1}$) | **2.23** | Highly Stable | State-of-the-art unconditioned generation |
| **FM Conditional (Ref)** | Velocity ($v$, with $t$) | Bounded ($\mathbf{1}$) | 2.55 | Highly Stable | Baseline reference |

### Ablation Study: Ambient Dimension vs. Parameterization Stability
To isolate high-dimensional concentration from parameterization stability, a 2D concentric circles dataset was embedded into higher-dimensional ambient spaces $\mathbb{R}^D$ using an orthogonal projection matrix $P \in \mathbb{R}^{D \times 2}$ ($P^T P = I$) across $D \in \{2, 8, 32, 128\}$.

| Ambient Dimension $D$ | Geometric Concentration | DDPM Blind (Noise $\epsilon$) | Flow Matching Blind (Velocity $v$) | Dynamical Mechanism |
| :---: | :--- | :--- | :--- | :--- |
| **$D=2$** | Minimal, noise shells overlap | Diffuse scatter, fails to form rings | Diffuse scatter, fails to form rings | Low codimension creates high posterior noise ambiguity |
| **$D=8$** | Weak concentration begins | Heavy background noise & blurred edges | **Sharp, clean concentric rings** | **Stability watershed**: FM bounded gain absorbs uncertainty |
| **$D=32$** | Moderate concentration | Noticeable variance and trajectory spread | **Extremely precise circular boundaries** | $\mathcal{O}(1/b(t))$ gain amplifies non-zero Jensen Gap in DDPM |
| **$D=128$** | Absolute concentration ($p(t\|u) \to \delta$) | **Converges to coherent rings** | **Extremely precise circular boundaries** | Estimation error vanishes faster than singular gain diverges |

### Key Findings
- **Parameterization dictates autonomous viability**: DDIM and DDPM completely fail without time conditioning (CIFAR-10 FID degrades to 40.90), not because the network lacks representation capacity, but because the singular effective gain $\mathcal{O}(1/b(t))$ acts as an explosive amplifier for the Jensen Gap during ODE integration. Velocity-based models (Flow Matching and uEDM) achieve competitive FIDs of 2.61 and 2.23 by eliminating singular gain coefficients.
- **Concentration of measure acts as an error suppressor**: In extreme dimensions ($D=128$), geometric shell concentration forces estimation errors to zero rapidly enough to rescue even unstable noise-prediction parameterizations. However, in realistic image feature spaces where effective intrinsic dimensions remain moderate, velocity parameterization is essential for robustness.

## Highlights & Insights
- **Autonomous diffusion formalized as Riemannian gradient flow**: Proves that time-agnostic generation is not heuristic blind denoising, but rather an exact preconditioned Riemannian gradient flow on the marginal energy $E_{\text{marg}}(u) = -\log p(u)$. The effective gain $\lambda(t)$ functions as a natural conformal metric that neutralizes data manifold singularities.
- **The Jensen Gap identifies the exact failure point of autonomous DDPM**: By decomposing sampling error into Gain $\times$ Estimation Error, the paper mathematically pinpoints how the convexity of $1/x$ prevents noise-predicting models from achieving stable sampling when conditioned noise inputs are omitted.
- **Foundational implication for unified architecture design**: The findings demonstrate that removing time conditioning from generative models is completely viable without quality loss, provided one adopts a velocity-based formulation. This paves the way for simplified, time-invariant generative backbones in diffusion and flow architectures.

## Limitations & Future Work
- **Reliance on continuous manifold and high codimension assumptions**: The local convergence proofs require $D-d > 2$. In domains with dense discrete structures or where intrinsic dimensionality approaches the ambient dimension, the Inverse-Gamma weak convergence rate may slow down.
- **Adaptive step-size integrator evaluation**: Empirical evaluations focused on uniform-step ODE solvers. Investigating whether autonomous velocity fields introduce localized stiffness in advanced multi-step or adaptive-step integrators (e.g., DPM-Solver) remains an open question.
- **Extensions to multimodal unified fields**: Future investigations could explore designing explicit Riemannian preconditioners to accelerate transport in the high-noise, covariance-dominated regime, potentially enabling time-agnostic unified multimodal flow networks.

## Related Work & Insights
- **vs. Kadkhodaie et al. (2026) BDDMs**: Kadkhodaie et al. provided a statistical analysis of blind diffusion focusing on Langevin SDE discretizations in low-dimensional data regimes ($k \ll d$). Sahraee-Ardakan et al. generalize this into a unified geometric framework covering arbitrary affine schedules, deriving the marginal energy Riemannian flow and identifying why velocity parameterization succeeds where noise prediction fails.
- **vs. Equilibrium Matching (Wang & Du, 2025)**: EqM introduced time-invariant equilibrium vector fields. This paper grounds EqM's empirical success by proving it implements a higher-order conformal gain $\lambda(t) \approx t^2$, causing the vector field to naturally vanish at the manifold boundary to create stable equilibrium attractors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Formulates autonomous diffusion as Riemannian gradient flow on marginal energy and discovers the Jensen Gap amplifier mechanism)
- Experimental Thoroughness: ⭐⭐⭐⭐☆ (Compelling synthetic manifold ablations and image benchmarks validate the theory; scaling to high-resolution foundation models would be valuable)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally rigorous mathematical derivations accompanied by clean, intuitive geometric visualizations)
- Value: ⭐⭐⭐⭐⭐ (Delivers essential theoretical clarity to autonomous generative modeling, definitively settling the necessity of noise conditioning)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Mitigating Noise Shift in Denoising Generative Models with Noise Awareness Guidance](../../ICLR2026/image_generation/mitigating_noise_shift_in_denoising_generative_models_with_noise_awareness_guida.md)
- [\[CVPR 2026\] What Is It Like to Be a Noise? An Entropy-based Gaussian Noise Regularization for Diffusion Models](../../CVPR2026/image_generation/what_is_it_like_to_be_a_noise_an_entropy-based_gaussian_noise_regularization_for.md)
- [\[ECCV 2026\] OTCache: Optimal Transport for Geometry-Aware Caching in Diffusion Models](https://en.papernotes.org/ECCV2026/image_generation/otcache_optimal_transport_for_geometry-aware_caching_in_diffusion_models/)
- [\[ECCV 2026\] InstaEdit: Instant Image Editing via Optimized Noise Prediction](https://en.papernotes.org/ECCV2026/image_generation/instaedit_instant_image_editing_via_optimized_noise_prediction/)
- [\[ECCV 2026\] Rethinking Garment Conditioning in Diffusion-based Virtual Try-On: Decouple, Don't Denoise](https://en.papernotes.org/ECCV2026/image_generation/rethinking_garment_conditioning_in_diffusion-based_virtual_try-on_decouple_dont_/)

</div>

<!-- RELATED:END -->
