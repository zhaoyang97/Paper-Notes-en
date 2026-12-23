---
title: >-
  [Paper Note] Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models
description: >-
  [NeurIPS 2026][image_generation][Equilibrium Matching] Equilibrium Matching discards time-conditional dynamics in diffusion and flow models to learn time-invariant equilibrium gradients of implicit energy landscapes, enabling optimization-based sampling with 1.90 FID on ImageNet 256x256.
tags:
  - NeurIPS 2026
  - image_generation
  - Equilibrium Matching
  - Energy-Based Models
  - Flow Matching
date: 2026-10-26
content_hash: 78f2f50ce666318f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/equilibrium_matching_generative_modeling_with_implicit_energy-based_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/equilibrium_matching_generative_modeling_with_implicit_energy-based_models/) for clean math rendering, diagrams, and cross-venue search.

# Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.02300](https://arxiv.org/abs/2510.02300)  
**Paper**: [https://arxiv.org/abs/2510.02300](https://arxiv.org/abs/2510.02300)  
**Code**: [https://raywang4.github.io/equilibrium_matching/](https://raywang4.github.io/equilibrium_matching/)  
**Area**: Image Generation  
**Keywords**: Equilibrium Matching, Implicit Energy-Based Models, Optimization-Based Sampling, Flow Matching, Image Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/equilibrium_matching_generative_modeling_with_implicit_energy-based_models/](https://en.papernotes.org/NeurIPS2026/image_generation/equilibrium_matching_generative_modeling_with_implicit_energy-based_models/)  

## TL;DR
Equilibrium Matching (EqM) replaces the time-conditional non-equilibrium dynamics of diffusion and flow models with a time-invariant equilibrium gradient field over an implicit energy landscape whose gradient vanishes on the data manifold, turning generative sampling into gradient descent optimization that achieves 1.90 FID on ImageNet 256×256 and natively handles partially noised denoising and OOD detection.

## Background & Motivation
Diffusion and flow matching (FM) models have driven massive breakthroughs in continuous generative modeling by interpolating between data and noise and training neural networks to predict time-dependent denoising vector fields or score functions. However, standard diffusion and flow frameworks fundamentally rely on non-equilibrium dynamics: models require continuous time or noise level conditioning to learn distinct velocity vectors at each noise scale, and inference sampling is strictly tied to a prescribed integration trajectory across a fixed time horizon $[0, 1]$. Deviating from pure noise initializations or altering step-size grids inevitably degrades generation quality.

In principle, learning time-invariant equilibrium dynamics without noise conditioning could eliminate rigid scheduling and allow optimization-based inference. Yet, directly removing time conditioning from diffusion or flow models (as explored by Sun et al. in 2025) severely hurts generation fidelity. Meanwhile, classical energy-based models (EBMs) define time-invariant equilibrium landscapes but suffer from notorious training instability under contrastive divergence and MCMC sampling, failing to scale to high-resolution images. Recent two-stage hybrids like Energy Matching require separate training stages and still lag behind flow baselines. The root cause of this degradation is that standard flow matching targets are mathematically incompatible with conservative equilibrium dynamics—ground-truth data points are not modeled as true stationary points or energy minima.

Equilibrium Matching resolves this contradiction by rethinking continuous generative modeling from an energy-landscape perspective. **Core idea: by designing target gradients that vanish on the real data manifold while scaling up towards noise, Equilibrium Matching learns a time-invariant conservative gradient field without time or noise conditioning, reformulating inference sampling as gradient descent optimization with adaptive compute.**

## Method

### Overall Architecture
Equilibrium Matching (EqM) replaces time-conditional ODE/SDE dynamics with an optimization trajectory on a learned implicit energy landscape where data samples form local minima. During training, corrupted samples $x_\gamma = \gamma x + (1-\gamma)\epsilon$ are created by interpolating training images $x$ and Gaussian noise $\epsilon$, where $\gamma \sim \mathcal{U}(0,1)$ remains implicit and unseen by the model. The unconditioned network $f(x_\gamma)$ directly predicts a descent vector $(\epsilon - x)$ scaled by a magnitude function $c(\gamma)$ that decays to zero at real data points. At inference time, sample generation reduces to unconstrained optimization: starting from random noise or partially corrupted images, samples are obtained via gradient descent (such as Nesterov Accelerated Gradient) with adaptive step sizes, which dynamically terminate when the gradient norm falls below a threshold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training Inputs: Image x and Gaussian Noise ε<br/>Implicit Interpolation x_γ = γ x + (1-γ) ε"] --> B["Target Gradient Field Formulation<br/>Descent direction (ε - x) with vanishing weight c(γ)"]
    B --> C["Equilibrium Network f(x_γ)<br/>Unconditioned model predicting stationary gradient field"]
    C --> D["Explicit Energy Modeling (Optional EqM-E)<br/>Align scalar g(x_γ) input gradient via autograd"]
    D --> E["Optimization-Based Sampling & Adaptive Compute<br/>Iterative NAG-GD descent with dynamic early stopping"]
    E --> F["Generated Samples Converged to Energy Minima"]
```

### Key Designs

**1. Target Gradient Field Formulation: Manifold Zero-Stationary Constraint**

Simply stripping noise conditioning from standard Flow Matching fails because the target velocity $x - \epsilon$ maintains non-zero velocity at data points, preventing real samples from acting as stable attractors. EqM reverses the vector direction to descend from noise to data $(\epsilon - x)$ and modulates it by a gradient magnitude function $c(\gamma)$, yielding the training objective:
$$\mathcal{L}_{\text{EqM}} = \mathbb{E}_{x,\epsilon,\gamma} \left\| f(x_\gamma) - (\epsilon - x)c(\gamma) \right\|^2$$
To ensure that ground-truth samples correspond to local minima of the underlying energy landscape, $c(\gamma)$ must enforce $c(1) = 0$. Systematically exploring linear, constant, and piecewise functions revealed that truncated decay performs best: maintaining full gradient magnitude far from data ($\gamma \le a$) and decaying linearly to zero as samples approach the data manifold ($\gamma > a$):
$$c_{\text{trunc}}(\gamma) = \begin{cases} 1, & \gamma \le a \\ \frac{1-\gamma}{1-a}, & \gamma > a \end{cases}$$
Configuring the threshold at $a=0.8$ with an overall gradient multiplier $\lambda=4.0$ guarantees that in high dimensions, ground-truth samples achieve approximately zero gradient $\|f(x^{(i)})\|_2 \approx 0$, and any local minimum $\hat{x}$ where $f(\hat{x})=0$ satisfies $P(\hat{x} \in \mathcal{X}) \approx 1$.

**2. Explicit Energy Modeling: Scalar Potentials via Gradient Alignment**

To extend EqM beyond implicit vector fields and enable direct scalar energy evaluation for out-of-distribution (OOD) detection and model composition, the authors formulate Equilibrium Matching with Explicit Energy (EqM-E). A scalar energy function $g(x_\gamma)$ is parameterized such that its input gradient matches the target field:
$$\mathcal{L}_{\text{EqM-E}} = \mathbb{E}_{x,\epsilon,\gamma} \left\| \nabla g(x_\gamma) - (\epsilon - x)c(\gamma) \right\|^2$$
Without introducing extra network parameters, two scalar formulations are derived from the backbone $f$: a dot product energy $g(x_\gamma) = x_\gamma \cdot f(x_\gamma)$ (yielding $\nabla g(x_\gamma) = f(x_\gamma) + x_\gamma^T \nabla f(x_\gamma)$) and a squared $L_2$ norm energy $g(x_\gamma) = -\frac{1}{2}\|f(x_\gamma)\|_2^2$. The dot product parameterization demonstrates significantly superior optimization stability and generation fidelity compared to the $L_2$ formulation, successfully providing unnormalized log-density estimates without MCMC divergence.

**3. Optimization-Based Sampling & Adaptive Compute: Flexible Gradient Descent**

Because EqM learns a time-invariant conservative gradient field rather than a time-dependent non-equilibrium velocity, sampling is naturally cast as numerical optimization. The standard update is vanilla gradient descent: $x_{k+1} \leftarrow x_k - \eta f(x_k)$. Assuming the energy function is $L$-smooth and bounded below, gradient descent with step size $\eta \le 1/L$ converges to stationary points at a rate of $\mathcal{O}(1/K)$ over $K$ steps.

To accelerate sampling dynamics, classical first-order optimization techniques are directly deployed. Adopting Nesterov Accelerated Gradient (NAG-GD):
$$x_{k+1} \leftarrow x_k - \eta f\big(x_k + \mu(x_k - x_{k-1})\big)$$
Evaluating gradients at look-ahead positions provides momentum across plateaus and valleys, yielding substantial FID gains particularly under compressed step budgets (20–50 steps). Furthermore, optimization perspective enables adaptive compute allocation: stopping iterations once the gradient norm satisfies $\|f(x_k)\|_2 < g_{\text{min}}$ allows simple instances to terminate early, saving up to 60% of function evaluations without noticeable quality degradation.

### A Worked Example
Generating a class-conditional image on ImageNet 256×256 unfolds through the following optimization trajectory:
1. **Initialization**: Sample an initial latent tensor $x_0 \sim \mathcal{N}(0, I)$ from standard Gaussian noise. Set look-ahead momentum history $x_{-1} = x_0$, step size $\eta = 0.0017$, look-ahead factor $\mu = 0.3$, and gradient stopping threshold $g_{\text{min}} = 10$.
2. **Look-Ahead Evaluation**: At step $k$, compute look-ahead iterate $x_k^{\text{look}} = x_k + \mu(x_k - x_{k-1})$, passing it through the transformer backbone to obtain equilibrium gradient vector $g_k = f(x_k^{\text{look}})$.
3. **Descent Update**: Update state along the negative gradient direction $x_{k+1} = x_k - \eta g_k$.
4. **Adaptive Early Exit**: Compute the Euclidean norm $\|g_k\|_2$. If $\|g_k\|_2 < g_{\text{min}}$, the trajectory has entered the zero-gradient basin of the data manifold, terminating immediately; otherwise, iterations proceed until the maximum step limit (e.g., 250 steps). No time conditioning is tracked, operating purely as gradient descent on an energy surface.

### Loss & Training
EqM is trained with mean squared error (MSE) on transformer backbones (SiT/DiT variants from S/2 to XL/2). To eliminate noise/time conditioning, the timestep input $t$ is clamped to 0, removing time embedding modulations in adaptive LayerNorm layers. Training uses AdamW with batch size 256, constant learning rate $1 \times 10^{-4}$, $\beta_1=0.9$, $\beta_2=0.999$, zero weight decay, and no learning rate warmup. The default gradient landscape uses truncated decay with $a=0.8$ and multiplier $\lambda=4.0$.

## Key Experimental Results

### Main Results
On class-conditional ImageNet 256×256 generation, EqM-XL/2 trained for 1400 epochs achieves an FID of 1.90, outperforming leading GANs, diffusion models, and Flow Matching (SiT-XL/2):

| Model | Method Type | FID ↓ | sFID ↓ | IS ↑ |
|---|---|---|---|---|
| StyleGAN-XL | GAN | 2.30 | 4.02 | 265.1 |
| VDM++ | Diffusion | 2.12 | - | 267.7 |
| DiT-XL/2 | Diffusion | 2.27 | 4.60 | 278.2 |
| SiT-XL/2 | Flow Matching (FM) | 2.06 | 4.49 | 277.5 |
| **EqM-XL/2 (Ours)** | **Equilibrium Matching (EqM)** | **1.90** | 4.54 | 275.7 |

Evaluating various inference samplers on ImageNet 256×256 demonstrates that EqM consistently outperforms Flow Matching under both integration and optimization regimes:

| Model | Sampler | Step Size $\eta$ | NAG $\mu$ | FID ↓ |
|---|---|---|---|---|
| SiT-XL/2 | Euler (ODE) | 0.0040 | - | 2.10 |
| SiT-XL/2 | Heun (SDE) | 0.0040 | - | 2.06 |
| EqM-XL/2 | Euler (ODE) | 0.0017 | - | 1.93 |
| EqM-XL/2 | GD (Vanilla Gradient Descent) | 0.0017 | - | 1.93 |
| **EqM-XL/2** | **NAG-GD (Nesterov Accelerated GD)** | **0.0017** | **0.3** | **1.90** |

### Ablation Study
Ablating target gradient field parameterizations $c(\gamma)$ on EqM-B/2 (80 epochs):

| Target Field $c(\gamma)$ | Truncation $a$ | Baseline $b$ | FID ↓ | Description |
|---|---|---|---|---|
| constant | - | - | 40.81 | Equivalent to unconditional negative FM target |
| linear | - | - | 50.47 | Linear decay to 0; insufficient push near noise |
| truncated | 0.5 | - | 38.98 | Truncation with early decay |
| **truncated** | **0.8** | - | **38.34** | **Optimal field (reaches 32.85 with $\lambda=4$)** |
| truncated | 0.9 | - | 41.22 | Sharp boundary decay causes oscillations |
| piecewise | 0.8 | 0.8 | 38.84 | Initial magnitude below 1 |
| piecewise | 0.8 | 1.4 | 38.75 | Initial magnitude above 1 |

Out-of-distribution (OOD) detection performance (AUROC) with CIFAR-10 as in-distribution data demonstrates that the explicit energy variant EqM-E learns valid unnormalized densities:

| Model | SVHN | Textures | Constant | Average AUROC |
|---|---|---|---|---|
| PixelCNN++ | 0.32 | 0.33 | 0.71 | 0.45 |
| GLOW | 0.24 | 0.27 | - | 0.26 |
| IGEBM | 0.63 | 0.48 | 0.39 | 0.50 |
| **EqM-E (Ours)** | 0.55 | 0.49 | **1.00** | **0.68** |

### Key Findings
- **Vanishing Boundary Gradient is Essential**: The truncated decay schedule ($a=0.8$) paired with multiplier $\lambda=4.0$ delivers a dramatic boost (lowering FID to 32.85), proving that maintaining high gradients far from data while smoothly decaying to zero near the manifold is crucial for equilibrium stability.
- **Time Conditioning Hurts Equilibrium Dynamics**: In noise-conditional setups, truncated decay degrades FID from 36.68 to 41.89; in noise-unconditional models, it improves FID from 40.81 to 32.85, confirming that equilibrium landscapes require time-invariant modeling.
- **Step Size Robustness & Adaptive Compute**: Flow Matching relies strictly on $\eta = 1/N = 0.004$, collapsing under slight step-size variations. EqM remains robust across a broad step-size range and saves 60% of sampling compute via adaptive norm-based termination while preserving visual fidelity (FID 33.79 vs 32.85).
- **Partially Noised Denoising & Compositionality**: EqM directly accepts and denoises partially noised inputs (lower noise yields better FID), unlike flow models which fail without explicit timestep knowledge. Furthermore, multiple class-conditional EqM gradient fields can be directly summed to generate compositional scenes (e.g., panda + valley).

## Highlights & Insights
- **From Numerical ODE Integration to Unconstrained Optimization**: By redefining generative dynamics as time-invariant energy descent, EqM unlocks mature optimization tools (momentum, adaptive step sizes, line search) directly for generative inference.
- **Bridging Flow Matching and EBMs**: EqM sidesteps MCMC divergence in traditional EBMs by supervising gradients via deterministic interpolant directions, combining flow-matching scalability with EBM perks like OOD detection and concept composition.
- **Adaptive Test-Time Compute**: Monitoring gradient norms establishes a natural stopping criterion, granting generative models variable-compute inference similar to test-time scaling in reasoning models.

## Limitations & Future Work
- **Fidelity Gap in Explicit Energy Formulations**: Although EqM-E enables direct energy readout and superior OOD detection, backpropagating through network outputs incurs second-order gradient complexities, leading to a performance drop in generation FID compared to implicit EqM (73.40 vs 57.54 on B/4).
- **Architecture Sensitivity on CNN Baselines**: On CIFAR-10 with U-Net backbones, EqM outperforms unconditional flow baselines (3.36 vs 3.96 FID) but trails standard flow matching (2.09 FID), reflecting extensive hyperparameter co-adaptation in established flow repos.
- **Future Directions**: Exploring second-order quasi-Newton optimizers during sampling, extending EqM to latent video diffusion, and adapting equilibrium dynamics to discrete token generation.

## Related Work & Insights
- **vs Flow Matching / SiT**: FM learns time-dependent velocities integrated over $[0, 1]$; EqM learns time-invariant conservative gradients optimized via gradient descent, yielding superior FID and step-size flexibility.
- **vs Energy-Based Models (IGEBM)**: Traditional EBMs rely on contrastive divergence and Langevin dynamics which collapse in high dimensions; EqM matches regression gradients directly without MCMC.
- **vs Sun et al. (2025) (Noise-Unconditional Diffusion)**: Blindly removing time conditioning causes target mismatch; EqM theoretically enforces manifold zero-gradient boundary conditions $c(1)=0$, guaranteeing true stationary attractors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation connecting generative flows and equilibrium energy landscapes without time conditioning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive ImageNet scaling, sampler ablations, adaptive compute validation, and OOD/composition studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical foundations, intuitive geometric motivations, and transparent derivations.
- Value: ⭐⭐⭐⭐⭐ Establishes optimization-based generative sampling as a scalable and flexible alternative to ODE integration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Bridge Graphical Models: Coupling, Projection, and Current-Preserving Dynamics for Generative Modeling](https://en.papernotes.org/NeurIPS2026/image_generation/bridge_graphical_models_coupling_projection_and_current-preserving_dynamics_for_/)
- [\[ICML 2026\] A Diffusive Classification Loss for Learning Energy-based Generative Models](../../ICML2026/image_generation/a_diffusive_classification_loss_for_learning_energy-based_generative_models.md)
- [\[ICML 2026\] A Kinetic Energy Perspective of Flow Matching](../../ICML2026/image_generation/a_kinetic_energy_perspective_of_flow_matching.md)
- [\[ICML 2026\] Visual Implicit Autoregressive Modeling](../../ICML2026/image_generation/visual_implicit_autoregressive_modeling.md)
- [\[ICLR 2026\] LapFlow: Laplacian Multi-scale Flow Matching for Generative Modeling](../../ICLR2026/image_generation/lapflow_laplacian_multi-scale_flow_matching_for_generative_modeling.md)

</div>

<!-- RELATED:END -->
