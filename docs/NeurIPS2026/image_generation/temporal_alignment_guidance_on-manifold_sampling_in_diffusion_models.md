---
title: >-
  [Paper Note] Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Models] To tackle the off-manifold drift and severe fidelity degradation in diffusion models caused by external guidance and accelerated sampling, this paper proposes Temporal Alignment Guidance (TAG), which leverages a lightweight time predictor to evaluate Time-Linked Scores and actively pulls perturbed samples back to the target data manifold at every reverse step.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Diffusion Models"
  - "Guided Generation"
  - "Off-manifold Phenomenon"
  - "Temporal Alignment Guidance"
  - "Training-free Sampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.11057](https://arxiv.org/abs/2510.11057)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Guided Generation, Off-manifold Phenomenon, Temporal Alignment Guidance, Training-free Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/](https://en.papernotes.org/NeurIPS2026/image_generation/temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/)  

## TL;DR
To tackle the off-manifold drift and severe fidelity degradation in diffusion models caused by external guidance and accelerated sampling, this paper proposes Temporal Alignment Guidance (TAG), which leverages a lightweight time predictor to evaluate Time-Linked Scores and actively pulls perturbed samples back to the target data manifold at every reverse step.

## Background & Motivation
Diffusion models have emerged as a dominant paradigm across various generative domains, including vision, audio, molecular synthesis, and video. A pivotal factor underpinning their practical utility is the flexibility to incorporate guidance during the reverse denoising process—ranging from classifier-free guidance (CFG) to training-free guidance (TFG) and diffusion posterior sampling (DPS). As these models are increasingly deployed in downstream tasks such as inverse problems, black-box optimization, and multi-objective constrained generation, practitioners routinely augment the reverse drift with arbitrary external energy gradients or attribute losses to steer generation toward target specifications.

However, arbitrarily altering the learned reverse dynamics often drives intermediate samples into low-probability-density regions where the unconditional diffusion score $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ becomes unreliable. Because the neural score network is trained strictly on standard noisy data distributions, these score approximation errors compound rapidly across discrete sampling timesteps. This leads to the pronounced "off-manifold" phenomenon, causing severe visual artifacts, chemical instability, or outright structural collapse. Existing heuristics—such as input perturbations, score norm scaling, hard temporal reassignment (e.g., TCS), or symmetric time perturbations (e.g., TSG/SG)—often degrade or fail entirely under strong adversarial external guidance, lacking a principled, unified manifold-restoration mechanism.

The core tension stems from treating the timestep parameter merely as a passive, fixed schedule index rather than an uncertain conditional variable. When external forces displace a sample away from the expected data manifold, its true temporal identity is obscured. **Core idea: train a lightweight auxiliary time predictor to compute the Time-Linked Score (TLS) via the log-posterior gradient of time, and inject Temporal Alignment Guidance (TAG) at each reverse step to repel competing temporal manifolds and actively pull the sample back onto the valid data manifold.**

## Method

### Overall Architecture
The core principle of Temporal Alignment Guidance (TAG) is to treat the diffusion timestep not as an immutable scalar input, but as an informative conditioning variable with posterior uncertainty. At each reverse timestep $t$, alongside the base score network, TAG queries an auxiliary lightweight time predictor $\boldsymbol{\phi}$ that outputs the posterior probability distribution $p_\phi(t \mid \mathbf{x}_t)$. When external guidance (e.g., downstream measurement constraints or property penalties) shifts the sample into low-density off-manifold regions, TAG detects the deviation and computes the gradient of the log-posterior with respect to the sample, exerting a corrective force that projects the sample back onto the true manifold $\mathcal{M}_t$.

The sampling pipeline executes a two-phase update at each reverse timestep: first, it computes the Time-Linked Score to adjust the intermediate state into an on-manifold anchor $\tilde{\mathbf{x}}_t$; second, it applies the standard reverse diffusion step combining the base diffusion score and downstream task guidance to transition to timestep $t-1$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian Noise x_T ~ N(0, I)"] --> B["Time-Linked Score Estimation<br/>Lightweight time predictor computes log-posterior gradient"]
    B --> C["Temporal Alignment Guidance Correction<br/>Sample pulled back to target manifold M_t"]
    C --> D["Reverse Diffusion Step Update<br/>Base diffusion score + Task external guidance"]
    D -->|Step t > 0| B
    D -->|Reached t = 0| E["High-Fidelity On-Manifold Sample x_0"]
```

### Key Designs

**1. Time-Linked Score (TLS) and Manifold Attraction Dynamics**
In standard reverse diffusion, the score model takes a fixed timestep $t$ as input, remaining blind to whether $\mathbf{x}_t$ has drifted into an off-manifold regime. To quantify the divergence from the target temporal manifold $\mathcal{M}_t$, the authors formalize the Time-Linked Score (TLS) as the spatial gradient of the log-posterior over time:
$$\mathrm{TLS}(\mathbf{x}, t) := \nabla_{\mathbf{x}} \log p(t \mid \mathbf{x})$$
Applying Bayes' rule across discrete timesteps reveals a compelling theoretical decomposition:
$$\nabla_{\mathbf{x}} \log p(t_i \mid \mathbf{x}) = \sum_{k \neq i} \frac{p_{t_k}(\mathbf{x})}{p_{\mathrm{tot}}(\mathbf{x})} \left( \nabla_{\mathbf{x}} \log p_{t_i}(\mathbf{x}) - \nabla_{\mathbf{x}} \log p_{t_k}(\mathbf{x}) \right)$$
where $p_{\mathrm{tot}}(\mathbf{x}) = \sum_j p_{t_j}(\mathbf{x})$. When the sample strays into the low-density tail of the target distribution $p_{t_i}(\mathbf{x})$, the ratio $p_{t_k}(\mathbf{x})/p_{\mathrm{tot}}(\mathbf{x})$ increases. The resulting TLS gradient acts as a dual force field: the positive term $\nabla_{\mathbf{x}} \log p_{t_i}(\mathbf{x})$ pulls the sample back toward the target $t_i$ manifold, while the negative terms $-\nabla_{\mathbf{x}} \log p_{t_k}(\mathbf{x})$ actively repel it from competing manifolds, enabling the sample to escape flat, uninformative probability regions.

**2. Lightweight Time Predictor and Guidance Scheduling**
Because the true data density and analytical scores are intractable for complex continuous distributions, TAG trains an auxiliary time predictor network $\boldsymbol{\phi}$. The network takes noisy data $\mathbf{x}_t$ and outputs a logit vector predicting the discrete timestep label via standard categorical cross-entropy:
$$\mathcal{L}_{\text{tp}}(\boldsymbol{\phi}) = -\mathbb{E}_{t, \mathbf{x}_0} \left[ \log \left( \hat{\mathbf{p}}_\phi(\mathbf{x}_t)_t \right) \right]$$
The predictor is built using a simple CNN or MLP that requires negligible computational budget compared to the primary diffusion backbone (U-Net or DiT). During reverse sampling, the composite score under TAG is formulated as:
$$\mathrm{TAG}(\mathbf{x}, t) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \omega_t \cdot \nabla_{\mathbf{x}} \log p_\phi(t \mid \mathbf{x})$$
with an adaptive schedule $\omega_t = \omega_0 \sqrt{1 - \bar{\alpha}_t}$. In practice, this is implemented as an explicit corrective pre-step $\tilde{\mathbf{x}}_t \leftarrow \mathbf{x}_t + \omega_t \cdot \nabla \log p_\phi(t \mid \mathbf{x}_t)$ prior to solving the reverse SDE/ODE step, leaving the primary diffusion network untouched.

**3. Multi-Condition Reparameterization Scheme**
In applications requiring simultaneous adherence to multiple constraints $\mathbf{c}_1, \dots, \mathbf{c}_m$ (such as multiple molecular quantum properties or multi-attribute facial editing), training a combinatorial multi-conditioned time predictor $p(t \mid \mathbf{x}_t, \mathbf{c}_1, \dots, \mathbf{c}_m)$ is computationally prohibitive. The authors resolve this through a hierarchical Bayesian inference formulation, proving that a first-order Taylor expansion yields an effective single-condition approximation:
$$\mathbf{x}_t' \approx \mathbf{x}_t - \eta_t^2 \nabla_{\mathbf{x}_t} \ell_1(\mathcal{A}_1(\hat{\mathbf{x}}_0), \mathbf{c}_1)$$
such that $p(t \mid \mathbf{x}_t, \mathbf{c}_1, \mathbf{c}_2) \approx p(t \mid \mathbf{x}_t', \mathbf{c}_2)$. Iteratively subtracting the respective gradient steps enables an unconditional or single-attribute time predictor to accurately steer multi-conditioned sampling trajectories, entirely eliminating the need for joint multi-attribute predictor training.

### Loss & Training
The time predictor $\boldsymbol{\phi}$ is pre-trained independently on the forward diffusion trajectory $(\mathbf{x}_t, t)$ across discrete timesteps $\{1, \dots, T\}$. It converges rapidly within tens of thousands of steps on modest hardware. During inference, the base diffusion model $\boldsymbol{\theta}$ is frozen without any fine-tuning. TAG operates as a modular, training-free plug-in compatible with standard samplers including DDPM, DDIM, DPS, TFG, and test-time reward alignment frameworks like DAS.

## Quantitative Evaluation

### Main Experiments
TAG is evaluated comprehensively on the standard TFG benchmark across diverse modalities, including image restoration (Gaussian deblurring, super-resolution), class-conditional generation, audio restoration (declipping, inpainting), and 3D molecular property control. Results demonstrate substantial gains in sample fidelity (FID, LPIPS, FAD) alongside enhanced or preserved conditioning validity.

| Task / Dataset | Evaluation Metric | DPS Baseline | DPS + TAG (Ours) | Rel. Impr. | TFG Baseline | TFG + TAG (Ours) | Rel. Impr. |
|---|---|---|---|---|---|---|---|
| Deblur (Cat) | FID ↓ / LPIPS ↓ | 139.7 / 0.613 | **128.9** / **0.570** | +7.7% / +7.0% | 64.2 / 0.154 | **62.7** / **0.151** | +2.3% / +1.9% |
| Super-resolution (Cat) | FID ↓ / LPIPS ↓ | 139.0 / 0.614 | **128.3** / **0.572** | +7.7% / +6.8% | 65.5 / 0.187 | **64.7** / **0.175** | +1.2% / +6.4% |
| Class Guidance (CIFAR-10) | FID ↓ / Acc. ↑ (%) | 217.1 / 57.5 | **190.4** / **63.2** | +12.3% / +9.9% | 114.1 / 55.8 | **102.7** / **61.5** | +10.0% / +10.2% |
| Class Guidance (ImageNet) | FID ↓ / Acc. ↑ (%) | 196.9 / 24.5 | **192.2** / 22.9 | +2.4% / -6.5% | 231.0 / 14.3 | **219.4** / **17.8** | +5.0% / +24.5% |
| Audio Declipping | FAD ↓ / DTW ↓ | 2.41 / 191 | **2.33** / **189** | +3.3% / +1.0% | 1.42 / 256 | **0.74** / **120** | +47.9% / +53.1% |
| Audio Inpainting | FAD ↓ / DTW ↓ | 2.26 / 176 | **2.25** / **157** | +0.4% / +10.8% | 0.52 / 74 | **0.42** / **51** | +19.3% / +31.1% |

In 3D molecular generation (QM9 property control with EDM), where naive external guidance notoriously shatters physical-chemical valency constraints, TAG yields dramatic improvements in molecular Atom Stability (Stab.) and Mean Absolute Error (MAE):

| Target Property | Metric | DPS Baseline | DPS + TAG (Ours) | TFG Baseline | TFG + TAG (Ours) | TCS [Jung 2024] | TSG [Sadat 2024] |
|---|---|---|---|---|---|---|---|
| Polarizability $\alpha$ | MAE ↓ / Stab. ↑ (%) | 13.33 / 28.4 | **7.96** / **96.4** | 8.91 / 19.2 | **4.46** / **43.6** | 11.44 / 15.3 | 25.07 / 70.2 |
| Dipole $\mu$ | MAE ↓ / Stab. ↑ (%) | 4779.92 / 34.4 | **1.48** / **97.2** | 2.41 / 26.3 | **1.28** / **94.3** | 1.60 / 6.3 | N/A / N/A |
| Heat capacity $C_v$ | MAE ↓ / Stab. ↑ (%) | 3.47 / 36.2 | **3.03** / **93.0** | 2.65 / 96.2 | **2.67** / **96.7** | 3.17 / 19.6 | 4.18 / 82.9 |
| Gap $\epsilon_\Delta$ | MAE ↓ / Stab. ↑ (%) | 1.65 / 10.6 | **1.29** / **93.5** | 1.40 / 16.1 | **0.78** / **82.8** | 1.58 / 13.9 | 1.39 / 48.7 |

### Ablation Studies & Analysis
In a controlled corrupted reverse diffusion experiment with artificial Gaussian noise injection $\sigma$, the paper examines the interaction between guidance strength $\omega$, generation quality, and the Time-Gap metric:

| Noise Level $\sigma$ | TAG Strength $\omega$ | Time-Gap (TG) ↓ | FID ↓ | Inception Score (IS) ↑ |
|---|---|---|---|---|
| 0.1 | 0.0 (No TAG) | 104.1 | 193.6 | 2.37 |
| 0.1 | 0.5 | 47.9 | 127.7 | 3.65 |
| 0.1 | 1.0 | 41.8 | **120.9** | **3.69** |
| 0.1 | 2.0 | **39.0** | 132.6 | 3.33 |
| 0.1 | 4.0 | 44.4 | 159.8 | 3.00 |
| 0.2 | 0.0 (No TAG) | 229.6 | 351.4 | 1.50 |
| 0.2 | 1.0 | 175.5 | 323.7 | 1.61 |
| 0.2 | 4.0 | **103.4** | **246.3** | **1.70** |
| 0.3 | 0.0 (No TAG) | 274.0 | 410.1 | 1.28 |
| 0.3 | 4.0 | **197.8** | **361.2** | **1.31** |

In few-step accelerated sampling where discretization errors induce off-manifold drift, TAG delivers substantial FID reductions without external guidance (CIFAR-10 1-step FID drops from 460.0 to 271.1, a 41.1% reduction; 3-step FID drops from 234.1 to 160.5; ImageNet 1-step drops from 430.3 to 352.8). When scaling to large-scale text-to-image models (Stable Diffusion v1.5 with DAS reward alignment), TAG boosts the aesthetic score from 7.948 to 9.087 while shrinking Time-Gap from 90.04 to 28.84; for multi-objective aesthetic+CLIP alignment, Time-Gap is cut in half from 20.73 to 9.765.

### Key Insights
- **Time-Gap Metric as an Explicit Off-Manifold Quantifier**: The Time-Gap metric $\frac{1}{T}\sum_{t=1}^T |\arg\max \boldsymbol{\phi}(\mathbf{x}_t) - t|$ displays an inverse monotonic relationship with visual quality; minimizing this gap directly recovers generation fidelity.
- **Robustness Against Aggressive Guidance Strength**: Increasing DPS strength from 1.0 to 5.0 causes vanilla DPS to break down completely (CIFAR-10 FID degrades from 217.1 to 384.8 with accuracy collapsing to 29.4%), whereas DPS+TAG maintains stable generation (FID 347.8, accuracy 41.0%).
- **Multi-Conditioning via Reparameterization**: Grounded in theoretical MAP analysis, an unconditional time predictor achieves 85.9% stability across 6 simultaneous molecular properties, rivaling a bespoke multi-condition predictor (91.2%) and vastly outpacing naive linear combinations (56.0%).

## Strengths & Insights
- Reconceptualizing timestep as an uncertain conditioning variable rather than a static index unveils the repulsive and attractive nature of the Time-Linked Score, providing rigorous convergence guarantees on total variation (TV) distance reduction via modified Langevin dynamics.
- Lightweight, training-free plug-and-play operation: the time predictor requires minimal compute (minutes on a single GPU) and injects guidance during test-time sampling without altering base model weights.
- Exceptional versatility across modalities: unifies inverse problems, multi-attribute synthesis, few-step sampling error mitigation, and test-time reward alignment under a single theoretical framework.

## Limitations & Future Work
- Accuracy of the time predictor degrades in extreme noise regimes ($t \to T$) or low-dimensional spaces due to severe distribution overlap, reducing alignment efficacy in the initial reverse steps.
- The scalar guidance coefficient $\omega_0$ still requires task-specific calibration via grid search, as excessive guidance strength can induce slight over-correction.
- Future investigations could explore applying TAG to discrete state-space diffusion models and diffusion-based reinforcement learning planners.

## Related Work & Comparison
- **vs. TCS [Jung et al., 2024]**: TCS performs a hard reassignment of the solver timestep $\tilde{t} = \arg\max \boldsymbol{\phi}(\mathbf{x}_t)$; TAG leaves the base schedule intact and applies the soft TLS gradient as an additive corrective force to the sample, integrating repulsion across all timesteps.
- **vs. TSG / Self-Guidance [Sadat et al., 2024; Li et al., 2024b]**: Perturbing time inputs relies on local symmetric sensitivity in the score network; TAG leverages a distinct time classifier that captures global non-symmetric temporal posterior gradients.
- **vs. Classifier-Free Guidance (CFG)**: CFG trades sample diversity for condition adherence without awareness of manifold drift; TAG operates orthogonally, specifically correcting off-manifold score errors introduced by arbitrary guidance.

## Score
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical formulation deriving on-manifold guidance from temporal posterior gradients with TV-distance bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across image restoration, classification, 3D molecules, audio, and large-scale text-to-image reward alignment.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive theoretical narrative accompanied by comprehensive empirical validation.
- Impact: ⭐⭐⭐⭐⭐ Highly practical, universal solution for off-manifold artifacts in guided and test-time aligned diffusion sampling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Best-of-$N$ Guidance for Test-time Diffusion Alignment](https://en.papernotes.org/NeurIPS2026/image_generation/best-of-n_guidance_for_test-time_diffusion_alignment/)
- [\[NeurIPS 2026\] Best-of-N Guidance for Test-Time Diffusion Alignment](https://en.papernotes.org/NeurIPS2026/image_generation/best_of_n_guidance_for_test_time_diffusion_alignment/)
- [\[ICML 2026\] Temporal Difference Learning for Diffusion Models](../../ICML2026/image_generation/temporal_difference_learning_for_diffusion_models.md)
- [\[NeurIPS 2026\] Align & Invert: Solving Inverse Problems with Diffusion and Flow-based Models via Representation Alignment](https://en.papernotes.org/NeurIPS2026/image_generation/align_invert_solving_inverse_problems_with_diffusion_and_flow-based_models_via_r/)
- [\[NeurIPS 2026\] Asymptotically Exact Negative Guidance of Diffusion Models via Positive-Unlabeled Learning](https://en.papernotes.org/NeurIPS2026/image_generation/asymptotically_exact_negative_guidance_of_diffusion_models_via_positive-unlabele/)

</div>

<!-- RELATED:END -->
