---
date: 2026-10-28
content_hash: 7d938c7feef8b1fb
description: '[NeurIPS 2026][Image Generation][Diffusion Models] By analyzing the
  decoupled training dynamics of a minimal linear diffusion model across tangent and
  normal subspaces, this paper derives the analytical optimal prediction target $k^*
  = D / (D + d)$ for flow matching, and proposes $k$-Diff—an end-to-end framework
  that learns the optimal prediction target via a single trainable scalar.'
tags:
- NeurIPS 2026
- Image Generation
- Diffusion Models
- Prediction Target
- Flow Matching
- Data Dimensionality
- Adaptive Target Learning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_model_predictions_through_dimensionality/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_model_predictions_through_dimensionality/) for clean math rendering, diagrams, and cross-venue search.

# Revisiting Diffusion Model Predictions Through Dimensionality

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21419](https://arxiv.org/abs/2601.21419)  
**OpenReview**: [https://openreview.net/forum?id=NAHtkZBZqR](https://openreview.net/forum?id=NAHtkZBZqR)  
**Paper**: [https://arxiv.org/abs/2601.21419](https://arxiv.org/abs/2601.21419)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Prediction Target, Flow Matching, Data Dimensionality, Adaptive Target Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_model_predictions_through_dimensionality/](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_model_predictions_through_dimensionality/)  

## TL;DR
By analyzing the decoupled training dynamics of a minimal linear diffusion model across tangent and normal subspaces, this paper derives the analytical optimal prediction target $k^* = D / (D + d)$ for flow matching, and proposes $k$-Diff—an end-to-end framework that learns the optimal prediction target via a single trainable scalar.

## Background & Motivation
A foundational design choice in diffusion and flow matching generative models is the neural network prediction target. Early diffusion architectures operating on low-dimensional or compressed representations predominantly relied on noise prediction ($\boldsymbol{\varepsilon}$-prediction); subsequent developments in straight probability paths and variance preservation established velocity prediction ($\boldsymbol{v}$-prediction) as the dominant objective across flow matching and EDM frameworks. However, as generative modeling scaled directly into high-resolution pixel spaces (e.g., SiD2, JiT), empirical findings revealed a stark paradigm shift: predicting the clean data directly ($\boldsymbol{x}$-prediction) dramatically outperformed velocity prediction in terms of training stability and detail synthesis. This empirical evolution demonstrates that the optimal prediction target is not invariant, but dynamically shifts depending on the underlying representation space.

Despite these empirical successes, the theoretical foundations remain incomplete. First, it remains unresolved whether the ideal objective is strictly confined to the standard discrete trinity of $\boldsymbol{\varepsilon}$, $\boldsymbol{v}$, and $\boldsymbol{x}$, or whether superior formulations exist within a broader continuous space. Second, prior attempts to justify $\boldsymbol{x}$-prediction have largely relied on qualitative intuition surrounding the "manifold hypothesis," lacking a rigorous quantitative formulation that explains how ambient and intrinsic dimensions govern training efficiency and loss equilibria. Consequently, the exact transition mechanism from $\boldsymbol{v}$ to $\boldsymbol{x}$ as dimensionality grows has never been formally characterized. Third, from a practical standpoint, practitioners facing a new dataset or representation format have had no principled guideline to determine the ideal target, having to resort to computationally prohibitive trial-and-error grid searches.

To overcome these theoretical and practical gaps, this paper establishes a rigorous theoretical framework based on an SNR-invariant linear diffusion model, tracking weight dynamics decomposed into tangent and normal subspaces. The theory reveals that data recovery along the manifold and noise elimination in the ambient orthogonal complement impose fundamentally conflicting requirements on network weights, proving that the optimal target is determined by data dimensionality with an analytical optimum at $k^* = D / (D + d)$. **Core idea: parameterize the generalized diffusion target as a continuous interpolation $\boldsymbol{u} = k\boldsymbol{x} - (1-k)\boldsymbol{n}$, analytically prove that the optimal target satisfies $k^* = D / (D + d)$ via orthogonal subspace loss equilibrium, and propose $k$-Diff to learn this optimal target end-to-end using a single backpropagated scalar.**

## Method

### Overall Architecture
In continuous-time diffusion and flow matching, the noisy state $\boldsymbol{z}$ and the network target $\boldsymbol{u}$ are parameterized as linear combinations of clean data $\boldsymbol{x} \in \mathbb{R}^D$ and standard Gaussian noise $\boldsymbol{n} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{I}_D)$: $\boldsymbol{z} = \alpha\boldsymbol{x} + \sigma\boldsymbol{n}$ and $\boldsymbol{u} = \varphi\boldsymbol{x} + \psi\boldsymbol{n}$. Under the standard flow matching framework, $\alpha = t$ and $\sigma = 1 - t$. To generalize discrete target selections into a unified spectrum, the authors introduce a continuous parameter $k \in [0, 1]$ such that $\boldsymbol{u} = k\boldsymbol{x} - (1-k)\boldsymbol{n}$. Here, $k=0$ recovers $\boldsymbol{\varepsilon}$-prediction, $k=0.5$ recovers $\boldsymbol{v}$-prediction, and $k=1$ recovers $\boldsymbol{x}$-prediction (up to scalar constants).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Data x and Gaussian Noise n"] --> Proj["Construct Noisy State z = t x + (1-t) n"]
    Proj --> Mode["Orthogonal Mode Decomposition<br/>Parallel Tangent Subspace W|| vs Perpendicular Subspace W⊥"]
    Mode --> Theo["Analytical Dimension Balance<br/>Loss Minimization Yields Closed-Form k* = D / (D + d)"]
    Theo --> KDiff["k-Diff Learnable Parameterization<br/>Scalar Parameter wk Mapped via Sigmoid to Target k"]
    KDiff --> LossOpt["Velocity Space Loss Alignment<br/>Map u_pred to Equivalent Velocity Field v_pred for L2 Loss"]
    LossOpt --> Out["Adaptive Generative Sampling<br/>Latent Space Converges to k=0.66, Pixel Space Snaps to k=1.0"]
```

The overall pipeline bridges fundamental theory and empirical training: the model decouples learning dynamics into manifold tangent and normal spaces to derive the dimensional equilibrium, while in practice, $k = \text{sigmoid}(w_k)$ is updated via standard backpropagation. The network outputs predicted generalized target $\hat{\boldsymbol{u}}$, which is transformed into velocity space $\hat{\boldsymbol{v}}$ to optimize a velocity-calibrated Mean Squared Error objective.

### Key Designs

**1. Orthogonal Mode Decomposition Dynamics: Unveiling the Tension Between Data Recovery and Noise Elimination**

To theoretically characterize how data geometry impacts target optimization, the analysis models data $\boldsymbol{x} \in \mathbb{R}^D$ residing on an intrinsically $d$-dimensional subspace spanned by an orthogonal projection matrix $\boldsymbol{P} \in \mathbb{R}^{D \times d}$ ($\boldsymbol{P}^\top\boldsymbol{P} = \boldsymbol{I}_{d\times d}$), where the intrinsic latents $\tilde{\boldsymbol{x}}$ are whitened ($\mathbb{E}[\tilde{\boldsymbol{x}}\tilde{\boldsymbol{x}}^\top] = \boldsymbol{I}_{d\times d}$). For a linear diffusion layer $\boldsymbol{W} \in \mathbb{R}^{D \times D}$ mapping $\boldsymbol{z} \to \boldsymbol{u}$, the continuous gradient descent dynamics $\tau \frac{\mathrm{d}\boldsymbol{W}}{\mathrm{d}\tilde{t}} = -\partial_{\boldsymbol{W}}\mathcal{L}$ project onto two invariant subspaces via $\boldsymbol{P}\boldsymbol{P}^\top$ and $\boldsymbol{I} - \boldsymbol{P}\boldsymbol{P}^\top$:

$$\tau \frac{\mathrm{d}\boldsymbol{W}_{\parallel}}{\mathrm{d}\tilde{t}} = -\int \widetilde{\mathcal{D}}\alpha \Big( (\alpha^2 + \sigma^2)\boldsymbol{W}_{\parallel} - (\varphi\alpha + \psi\sigma)\boldsymbol{P}\boldsymbol{P}^\top \Big)$$

$$\tau \frac{\mathrm{d}\boldsymbol{W}_{\perp}}{\mathrm{d}\tilde{t}} = -\int \widetilde{\mathcal{D}}\alpha \Big( \sigma^2 \boldsymbol{W}_{\perp} - \psi\sigma (\boldsymbol{I} - \boldsymbol{P}\boldsymbol{P}^\top) \Big)$$

This decomposition reveals a critical geometric asymmetry. The parallel component $\boldsymbol{W}_{\parallel}$ evolves along the data manifold tangent space and directly depends on the data signal parameters $\alpha$ and $\varphi$, representing active **data recovery**. Conversely, the perpendicular component $\boldsymbol{W}_{\perp}$ operates in the orthogonal ambient complement; its dynamics are completely decoupled from data properties ($\alpha, \varphi$), being solely driven by ambient **noise elimination** ($\sigma, \psi$). Because the relative weighting of these two orthogonal modes is governed by the ratio of ambient to intrinsic dimensions, any fixed prediction objective that ignores data geometry is inherently sub-optimal.

**2. Analytical Dimension Balance: Establishing the Closed-Form Optimum $k^* = D / (D + d)$**

Evaluating the loss at the dynamic equilibrium $\boldsymbol{W}^* = \boldsymbol{W}_{\parallel}^* + \boldsymbol{W}_{\perp}^*$ yields the exact decomposition of the optimal loss $\Delta^*$:

$$\Delta^* = \frac{1}{2}d \underbrace{\left( \int \widetilde{\mathcal{D}}\alpha (\varphi^2 + \psi^2) - \frac{\big(\int \widetilde{\mathcal{D}}\alpha(\varphi\alpha + \psi\sigma)\big)^2}{\int \widetilde{\mathcal{D}}\alpha(\alpha^2+\sigma^2)} \right)}_{\text{Parallel Tangent Loss}} + \frac{1}{2}(D - d) \underbrace{\left( \int \widetilde{\mathcal{D}}\alpha \psi^2 - \frac{\big(\int \widetilde{\mathcal{D}}\alpha \psi\sigma\big)^2}{\int \widetilde{\mathcal{D}}\alpha \sigma^2} \right)}_{\text{Perpendicular Ambient Loss}}$$

Under the flow matching configuration ($\alpha=t, \sigma=1-t, t \sim \mathcal{U}[0, 1]$) with parameterization $\varphi = k$ and $\psi = -(1-k)$, evaluating the integral expectations yields the quadratic loss in terms of scalar $k$: $\Delta^* = \frac{1}{16} \big[ 2(D+d)k^2 - 4Dk + (2D+3d) \big]$. Setting the derivative $\partial \Delta^* / \partial k = 0$ leads directly to the analytical closed-form minimum:

$$k^* = \frac{D}{D + d}$$

This formula quantifies three geometric regimes across generative modeling:
- **Dense / Low-Dimensional Data ($D \approx d$)**: When the manifold fills the ambient space, $k^* \approx 0.5$, rigorously proving that $\boldsymbol{v}$-prediction is the mathematical optimum for dense low-dimensional distributions;
- **Sparse / High-Dimensional Data ($D \gg d$)**: In high-resolution pixel space where the true image manifold dimension is negligible compared to the massive ambient pixel count, $k^* \to 1.0$, mathematically validating why pixel-space models must shift toward $\boldsymbol{x}$-prediction;
- **Intermediate Compressed Regimes**: In latent spaces where representations are compressed but still retain substantial ambient dimensions, $k^*$ resides between $0.5$ and $1.0$.

**3. k-Diff End-to-End Learnable Target: Bypassing Intrinsic Dimension Estimation via Scalar Backpropagation**

In practical scenarios, estimating the intrinsic dimension $d$ of complex, non-linear natural image manifolds is intractable. To bypass explicit dimension estimation, the authors propose $k$-Diff, parameterizing $k$ via an unconstrained learnable scalar $w_k$ transformed by a sigmoid: $k = \text{sigmoid}(w_k)$.

During training, the diffusion network estimates $\hat{\boldsymbol{u}} = \text{net}(\boldsymbol{z}, t)$, which is mapped to the equivalent velocity vector $\hat{\boldsymbol{v}}$ via:

$$\hat{\boldsymbol{v}} = \frac{(1 - 2k)\boldsymbol{z} + \hat{\boldsymbol{u}}}{k(1-t) + (1-k)t}$$

The loss gradient propagates back simultaneously to network parameters $\boldsymbol{\theta}$ and scalar $w_k$. To safeguard against division-by-zero near temporal boundaries, the denominator is numerically clamped with a lower threshold of 0.05. By introducing only a single learnable scalar parameter (negligible overhead), $k$-Diff autonomously navigates toward the empirical dimensional optimum $k^*$ during standard optimization.

### Loss & Training
The network is optimized end-to-end with the velocity-mapped L2 loss: $\mathcal{L}(\boldsymbol{\theta}, w_k) = \frac{1}{2} \mathbb{E}_{t, \boldsymbol{x}, \boldsymbol{n}} \big[ \|\hat{\boldsymbol{v}} - \boldsymbol{v}\|^2 \big]$. Training utilizes Adam ($\beta_1=0.9, \beta_2=0.95$) with a constant learning rate of $2 \times 10^{-4}$ and batch size 1024. Diffusion timesteps are sampled from a Logit-Normal distribution $\text{logit}(t) \sim \mathcal{N}(\mu, \sigma^2)$ ($\mu=0.0, \sigma=1.0$ for latent space; $\mu=-0.8, \sigma=0.8$ for pixel space). Image generation during inference employs the 2nd-order Heun ODE solver over 50 steps (NFE=99) with Classifier-Free Guidance (CFG).

## Key Experimental Results

### Main Results
The performance of $k$-Diff was rigorously benchmarked on ImageNet $256 \times 256$ and $512 \times 512$, spanning both latent-space (LightningDiT-XL/1) and pixel-space architectures (JiT-B/16 and JiT-B/32). Evaluations report 50k-sample FID and Inception Score (IS).

**Table 1: Generative Performance on ImageNet $256 \times 256$**

| Model Paradigm | Architecture & Method | Target Space | Parameters | GFLOPs | FID-50k ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| Latent-space Diffusion | DiT-XL/2 (Peebles & Xie, 2023) | Latent | 675+49M | 119 | 2.27 | 278.2 |
| Latent-space Diffusion | SiT-XL/2 (Ma et al., 2024) | Latent | 675+49M | 119 | 2.06 | 277.5 |
| Latent-space Diffusion | REPA (SiT-XL/2) (Yu et al., 2024) | Latent | 675+49M | 119 | 1.42 | 305.7 |
| Latent-space Diffusion | LightningDiT-XL/1 (Yao et al., 2025) | Latent | 675+49M | 119 | 1.35 | 295.3 |
| Latent-space Diffusion | **k-Diff (LightningDiT-XL/1)** (Ours) | Latent | 675+49M | 119 | **1.34** | **301.7** |
| Pixel-space Diffusion | ADM-G (Dhariwal & Nichol, 2021) | Pixel | 554M | 1120 | 4.59 | 186.7 |
| Pixel-space Diffusion | RIN (Jabri et al., 2022) | Pixel | 410M | 334 | 3.42 | 182.0 |
| Pixel-space Diffusion | SiD (UViT/2) (Hoogeboom et al., 2023) | Pixel | 2B | 555 | 2.44 | 256.3 |
| Pixel-space Diffusion | VDM++ (UViT/2) (Kingma & Gao, 2023) | Pixel | 2B | 555 | 2.12 | 267.7 |
| Pixel-space Diffusion | PixelFlow (XL/4) (Chen et al., 2025) | Pixel | 677M | 2909 | 1.98 | 282.1 |
| Pixel-space Diffusion | JiT-B/16 (Li & He, 2025) | Pixel | 131M | 25 | 3.66 | 275.1 |
| Pixel-space Diffusion | **k-Diff (JiT-B/16)** (Ours) | Pixel | 131M | 25 | **3.64** | **274.9** |

**Table 2: High-Resolution Generation on ImageNet $512 \times 512$**

| Space | Architecture & Baseline | Parameters | GFLOPs | FID-50k ↓ | IS ↑ |
|---|---|---|---|---|---|
| Latent | DiT-XL/2 | 675+49M | 525 | 3.04 | 240.8 |
| Latent | SiT-XL/2 | 675+49M | 525 | 2.62 | 252.2 |
| Latent | REPA (SiT-XL/2) | 675+49M | 525 | 2.08 | 274.6 |
| Latent | DDT-XL/2 | 675+49M | 525 | 1.28 | 305.1 |
| Pixel | ADM-G | 559M | 1983 | 7.72 | 172.7 |
| Pixel | RIN | 320M | 415 | 3.95 | 216.0 |
| Pixel | SiD (UViT/4) | 2B | 555 | 3.02 | 248.7 |
| Pixel | PixNerd (XL/16) | 700M | 583 | 2.84 | 245.6 |
| Pixel | JiT-B/32 (Li & He, 2025) | 133M | 26 | 4.02 | 271.0 |
| Pixel | **k-Diff (JiT-B/32)** (Ours) | 133M | 26 | **4.03** | **277.1** |

### Ablation Study
To validate the necessity of the single constant parameterization against more complex alternatives, extensive ablations were conducted on ImageNet $256 \times 256$ under LightningDiT-XL/1 trained for 64 epochs.

**Table 3: Ablation on Target Parameterization Degrees of Freedom and Time-Dependency**

| Target Configuration | Target Parameter Formulation | Time Bins | Learned Value(s) (Epoch 64) | FID-50k ↓ |
|---|---|---|---|---|
| **k-Diff (Single scalar, default)** | Interpolated $k\boldsymbol{x} - (1-k)\boldsymbol{n}$ | 1 (Constant) | $k = 0.522$ | **2.05** |
| Dual independent parameters ($k_0, k_1$) | Uncoupled $k_0\boldsymbol{x} - k_1\boldsymbol{n}$ | 1 (Constant) | $k_0=0.556, k_1=0.509$ | 2.04 |
| Time-dependent target $k(t)$ | 128 piecewise linear bins across $t$ | 128 (Time-varying) | Monotonic decline from 0.56 to 0.30 | 2.17 |

### Key Findings
- **Distinct Space-Driven Convergence Trajectories**: In pixel space (JiT-B/16), $k$ surges rapidly from its $0.5$ initialization to converge firmly at $k \approx 1.0$ within the first 5% of training (fewer than 30 epochs). In latent space (LightningDiT-XL/1), $k$ gradually ascends to settle at a steady-state value of **0.66**. This empirically confirms Theorem 3.2: pixel space has massive ambient redundancy demanding pure data prediction, whereas latent space operates in an intermediate geometric regime where $k^* = 0.66$ outperforms standard velocity prediction.
- **Constant Parameter Superiority Over Time-Varying Targets**: Piecewise linear time-dependent target $k(t)$ degrades generation (FID 2.17 vs. 2.05). A shifting target across noise levels creates training instability, while diminishing gradient support near boundaries under logit-normal sampling prevents effective learning at the endpoints.
- **Extended Training Stability**: When LightningDiT-XL/1 was trained up to 800 epochs, $k$-Diff reached an optimal peak FID of 1.22 at epoch 384 before settling at 1.34 at epoch 800, verifying long-term convergence stability.

## Highlights & Insights
- **First-Principles Derivation of Target Regimes**: The paper establishes the first closed-form theoretical relationship linking data dimensions to prediction targets ($k^* = D / (D + d)$), demystifying why high-resolution pixel diffusion intrinsically favors $\boldsymbol{x}$-prediction.
- **Elegant Orthogonal Subspace Analysis**: By decoupling gradient dynamics into tangent data recovery and normal noise elimination, the authors clarify the underlying tension in diffusion objectives without unnecessary black-box complexity.
- **Minimal Practical Footprint**: $k$-Diff requires only a single additional learnable scalar parameter and zero architectural alterations, providing an automated and plug-and-play solution across arbitrary generative representation spaces.

## Limitations & Future Work
- **Linearized and Whitened Subspace Assumptions**: The theoretical proof assumes global linear orthogonal embeddings and whitened covariance; non-linear manifold curvature and non-uniform density variations require further theoretical extensions.
- **Exploration in Multi-Modal and Non-Image Domains**: Validations are restricted to continuous image spaces (latent and pixel); extending $k$-Diff to video manifolds, 3D point cloud distributions, and discrete diffusion processes remains an open opportunity.
- **Dynamic Geometric Adaptation**: While constant $k$ outperformed piecewise linear $k(t)$ in early tests, theoretically optimal targets along curved trajectories may vary continuously; developing regularized time-dependent parameterizations represents a promising direction.

## Related Work & Insights
- **vs Flow Matching & EDM (Lipman et al., 2022; Karras et al., 2022)**: Flow matching typically treats $\boldsymbol{v}$-prediction as universally optimal; this work proves $\boldsymbol{v}$-prediction is only optimal when ambient space is fully dense ($D \approx d$).
- **vs JiT & SiD2 (Li & He, 2025; Hoogeboom et al., 2024)**: Previous pixel-space models relied on heuristic choices or qualitative manifold arguments for $\boldsymbol{x}$-prediction; this work provides the missing quantitative mathematical proof and a unified continuous framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Elegant, first-principles derivation of $k^* = D / (D + d)$ that directly answers an open fundamental question)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Comprehensive validation spanning both latent and pixel spaces at 256 and 512 resolutions with meticulous ablations)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptional mathematical clarity, rigorous appendix derivations, and structured presentation)
- Value: ⭐⭐⭐⭐⭐ (Eliminates empirical target tuning across new generative domains with negligible computational cost)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Revisiting Diffusion Fine-Tuning for Unsupervised Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_fine-tuning_for_unsupervised_domain_adaptation/)
- [\[AAAI 2026\] X2Edit: Revisiting Arbitrary-Instruction Image Editing through Self-Constructed Data and Task-Aware Representation Learning](../../AAAI2026/image_generation/x2edit_revisiting_arbitrary-instruction_image_editing_through_self-constructed_d.md)
- [\[ECCV 2026\] Through Van Gogh’s Eyes: Global Style Transfer with Diffusion Model](https://en.papernotes.org/ECCV2026/image_generation/through_van_goghs_eyes_global_style_transfer_with_diffusion_model/)
- [\[NeurIPS 2025\] Enhancing Diffusion Model Guidance through Calibration and Regularization](../../NeurIPS2025/image_generation/enhancing_diffusion_model_guidance_through_calibration_and_regularization.md)
- [\[ECCV 2026\] Revisiting Autoregressive Models for Generative Image Classification](https://en.papernotes.org/ECCV2026/image_generation/revisiting_autoregressive_models_for_generative_image_classification/)

</div>

<!-- RELATED:END -->
