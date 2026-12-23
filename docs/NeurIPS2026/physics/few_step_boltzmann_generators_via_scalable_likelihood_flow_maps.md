---
title: >-
  [Paper Note] Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps
description: >-
  [NeurIPS 2026][Others][Physics & Scientific Computing] Proposing SCALLOP, an unconstrained flow map distillation framework utilizing trace-free vectorized conditional divergence matching to enable fast few-step sampling and exact likelihood computation for molecular Boltzmann generators.
tags:
  - NeurIPS 2026
  - Others
  - Boltzmann Generators
  - Flow Matching
  - Likelihood Estimation
  - Molecular Conformation
  - Scientific Computing
date: 2026-10-30
content_hash: 18f753336cc86b24
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps/) for clean math rendering, diagrams, and cross-venue search.

# Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps

**Conference**: NeurIPS 2026  
**arXiv**: [2606.29110](https://arxiv.org/abs/2606.29110)  
**Paper**: [https://arxiv.org/abs/2606.29110](https://arxiv.org/abs/2606.29110)  
**Code**: [https://github.com/oxai/scallop](https://github.com/oxai/scallop)  
**Area**: Physics & Scientific Computing  
**Keywords**: Boltzmann Generators, Flow Map Distillation, Conditional Divergence Matching, Likelihood Estimation, Molecular Conformation Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps/](https://en.papernotes.org/NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps/)  

## TL;DR

Addressing the computational bottleneck where continuous flow likelihood estimation relies on high-variance Hutchinson trace estimators or expensive Jacobian determinants, this paper proposes **SCALLOP**, a trace-free, vectorizable conditional divergence matching framework that enables molecular Boltzmann generators to perform fast sampling and exact likelihood evaluation within a few function evaluations.

## Background & Motivation

In computational chemistry, biophysics, and materials science, sampling from unnormalized Boltzmann distributions to compute macroscopic thermodynamic observables (such as free energy differences) is a foundational task. Classical approaches use Boltzmann Generators as proposal distributions, reweighting generated conformations via self-normalized importance sampling (SNIS). This paradigm demands that generative models produce diverse atomic configurations while providing rapid, exact evaluations of sample probability density (model likelihood) in a single feedforward pass.

However, existing generative architectures exhibit a fundamental tension between expressive capacity and likelihood tractability. Discrete normalizing flows suffer from architectural rigidity and poor expressivity when modeling complex multi-atom systems with physical symmetries (e.g., SE(3) equivariance). Conversely, continuous normalizing flows (CNFs) and diffusion models provide flexible representations, but evaluating instantaneous variable change requires integrating velocity field divergences along ODE trajectories. In practice, divergence computation relies on Hutchinson trace estimators whose variance scales quadratically with system dimension, slowing training and introducing substantial estimation bias under few-step inference. Recent flow map distillation approaches either incur cubic Jacobian determinant costs (FALCON) or remain hindered by high-variance stochastic trace estimation (F2D2).

To break this bottleneck, this work explores whether high-order differential approximations and stochastic trace estimation can be eliminated entirely to construct an unbiased, low-variance, and easily vectorized likelihood distillation objective. **Core idea: Grounded in total derivatives of flow ODEs and spatial-temporal score conditioning identities, propose a trace-free vectorized conditional divergence matching objective (CDM-v) that converts Jacobian diagonal regression into closed-form Gaussian conditional targets, coupled with Lagrangian flow map self-distillation for simultaneous few-step sample and density evaluation.**

## Method

### Overall Architecture

SCALLOP builds on the Likelihood Flow Map operator, jointly modeling spatial transport and pathwise log-density accumulation. Taking noise samples and time pairs as inputs, the model extracts shared features through a Diffusion Transformer (DiT) backbone, decoupling outputs into a spatial displacement velocity head and a temporal log-density change head. During training, SCALLOP bypasses JVP-based Hutchinson trace estimation, introducing a closed-form vectorized conditional divergence matching loss (CDM-v) alongside flow matching loss to constrain instantaneous endpoints, using Lagrangian self-distillation (LSD) to internalize multi-step integral consistency into single-step inferences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prior Gaussian noise x_0 and time pair (t, s)"] --> B["Shared DiT Backbone Representation"]
    B --> C["1. Dual-Head Skip-Connection Likelihood Flow Map<br/>Spatial velocity u_θ & vectorized log-density head D_θ"]
    C --> D["2. Trace-Free Conditional Divergence Matching (CDM-v)<br/>Total derivative chain rule into analytical Gaussian target"]
    D --> E["3. Jacobian Diagonal Vectorized Regression<br/>Elevating scalar divergence to d-dimensional diagonal supervision"]
    E --> F["4. Molecular SE(3) Soft Symmetry Preservation<br/>Center-of-mass zeroing & random rotational augmentation"]
    F --> G["5. Few-Step Self-Normalized Importance Sampling<br/>Euler iterations output equilibrium conformations & exact densities"]
```

### Key Designs

**1. Dual-Head Skip-Connection Likelihood Flow Map Parameterization: Joint Conformation and Density Synthesis**

To output molecular 3D coordinates and corresponding generation probabilities simultaneously in few function evaluations (NFE), SCALLOP defines an augmented flow map operator $\Psi: \mathbb{R}^d \times [0, 1]^2 \to \mathbb{R}^{d+1}$ using scaled skip connections:
$$\Psi_\theta(x_t, t, s) = \begin{bmatrix} x_t \\ 0 \end{bmatrix} + (s - t) \begin{bmatrix} u_\theta(x_t, t, s) \\ D_\theta(x_t, t, s) \end{bmatrix}$$
The backbone uses a Diffusion Transformer (DiT), where the first 6 layers extract shared spatial-temporal representations, followed by separate 3-layer DiT heads predicting velocity field $u_\theta$ and density rate $D_\theta$. When the integration interval approaches zero ($s \to t$), outputs recover the instantaneous velocity $v_t(x_t)$ and negative divergence $-\nabla \cdot v_t(x_t)$. For $s > t$, the network directly fits finite-step displacement and integrated log-likelihood difference $\log p_s(x_s) - \log p_t(x_t)$, bypassing fine-grained ODE integration steps.

**2. Trace-Free Conditional Divergence Matching: Eliminating High-Order Differential Variance**

Standard flow models estimate instantaneous negative divergence via Hutchinson estimators $\mathbb{E}_\epsilon [\epsilon^\top \nabla v_t(x_t) \epsilon]$, whose variance explodes with dimensionality. SCALLOP utilizes the total derivative chain rule of log-density along the trajectory:
$$\frac{\mathrm{d}}{\mathrm{d}t} \log p_t(x_t) = \nabla \log p_t(x_t) \cdot v_t(x_t) + \partial_t \log p_t(x_t)$$
Under linear interpolation $x_t = (1-t)x_0 + t x_1$ with Gaussian prior $x_0 \sim \mathcal{N}(0, I)$, conditioning on endpoint $\xi = x_1$ allows spatial score $\nabla \log p_t(x_t|\xi)$ and temporal score $\partial_t \log p_t(x_t|\xi)$ to be expressed in closed analytical form. The resulting conditional divergence matching (CDM) objective:
$$\mathcal{L}_{\mathrm{CDM}}(\theta; t) = \mathbb{E}_{x_0, x_1} \left[ \left| D_\theta(x_t, t, t) + \frac{x_0}{1-t} \cdot \left( v_t(x_t) - (x_1 - x_0) \right) - \frac{d}{1-t} \right|^2 \right]$$
is strictly equivalent in expected gradient to divergence matching while completely avoiding Jacobian-vector products and stochastic trace projections.

**3. Jacobian Diagonal Vectorized Regression: Expanding Scalar Signals to Dense Supervisions**

Directly regressing scalar divergence creates an information bottleneck where multidimensional directional gradients cancel out. SCALLOP proposes vectorized conditional divergence matching (CDM-v), expanding the density head $D_\theta$ output from scalar $\mathbb{R}$ to vector space $\mathbb{R}^d$, supervising individual negative diagonal elements of the Jacobian $-\mathrm{diag}(\nabla v_t(x_t))$:
$$\mathcal{L}_{\mathrm{CDM\text{-}v}}(\theta; t) = \mathbb{E}_{x_0, x_1} \left[ \left\| D_\theta(x_t, t, t) + \frac{x_0}{1-t} \odot \left( v_t(x_t) - (x_1 - x_0) \right) - \frac{\mathbf{1}_d}{1-t} \right\|^2 \right]$$
This structural alignment provides dense gradient signals across microscopic coordinates, recovering the full scalar divergence at inference via simple inner product $\mathbf{1}_d \cdot D_\theta$.

**4. Molecular SE(3) Soft Symmetry Preservation: Translating Equivariance and Invariant Alignments**

In molecular conformation spaces, energy surfaces are invariant to rigid global rotations and translations. SCALLOP zeroes coordinates relative to the center of mass to eliminate translational degrees of freedom and applies random 3D rotation matrices per training batch. The displacement head $u_\theta$ and vectorized head $D_\theta$ are constrained to rotational equivariance, while summing $D_\theta$ components guarantees SE(3) invariance for scalar log-likelihoods.

### Loss Function / Training Strategy

The total training objective balances instantaneous boundary loss, vectorized conditional divergence matching, and Lagrangian self-distillation (LSD):
$$\mathcal{L}_{\mathrm{SCALLOP}}(\theta) = \int_0^1 \Bigl[ e^{-w_\psi(t,t)} \left( \mathcal{L}_v(\theta; t) + (1-t) \mathcal{L}_{\mathrm{CDM\text{-}v}}(\theta; t) \right) + w_\psi(t,t) \Bigr] \mathrm{d}t + \int_0^1 \int_0^s \Bigl[ e^{-w_\psi(t,s)} \mathcal{L}_{\mathrm{SD}}(\theta; t, s) + w_\psi(t,s) \Bigr] \mathrm{d}t \mathrm{d}s$$
where $\psi$ parameterizes learnable adaptive variance weighting. The self-distillation loss uses stop-gradient operators on target trajectories. Optimization uses AdamW (learning rate $10^{-4}$, weight decay $10^{-4}$, gradient clipping 10.0) with cosine scheduling and exponential moving averages (EMA rate 0.999).

## Key Experimental Results

### Main Evaluation

Evaluated across four alanine polypeptide systems (ALA-2 to ALA-6, dimensions $d=66$ to $d=189$) with $2 \times 10^5$ generated conformations under self-normalized importance sampling (SNIS), reporting effective sample size (ESS), energy 2-Wasserstein distance ($\mathcal{E}\text{-}\mathcal{W}_2$), and Ramachandran torsion angle 2-Wasserstein distance ($\mathbb{T}\text{-}\mathcal{W}_2$):

| System (Dim) | Metric | SCALLOP (Ours) | F2D2 | FALCON | FALCON-A | SBG-IS | NFE |
|---|---|---|---|---|---|---|---|
| **ALA-2** ($d=66$) | $\mathrm{ESS} \uparrow$ | 0.088 ± 0.001 | 0.066 ± 0.001 | 0.067 ± 0.013 | **0.097 ± 0.007** | 0.030 ± 0.012 | 4 |
| | $\mathcal{E}\text{-}\mathcal{W}_2 \downarrow$ | 0.555 ± 0.116 | 0.958 ± 0.114 | **0.225 ± 0.104** | 0.512 ± 0.038 | 0.873 ± 0.338 | 4 |
| | $\mathbb{T}\text{-}\mathcal{W}_2 \downarrow$ | 0.310 ± 0.027 | 0.383 ± 0.022 | 0.402 ± 0.021 | **0.180 ± 0.005** | 0.439 ± 0.129 | 4 |
| **ALA-3** ($d=99$) | $\mathrm{ESS} \uparrow$ | 0.088 ± 0.001 | 0.079 ± 0.001 | 0.077 ± 0.004 | **0.104 ± 0.004** | 0.052 ± 0.013 | 8 |
| | $\mathcal{E}\text{-}\mathcal{W}_2 \downarrow$ | 1.596 ± 0.028 | 2.155 ± 0.033 | **0.544 ± 0.013** | 1.385 ± 0.182 | 0.758 ± 0.506 | 8 |
| | $\mathbb{T}\text{-}\mathcal{W}_2 \downarrow$ | **0.212 ± 0.001** | 0.219 ± 0.001 | 0.452 ± 0.011 | 0.343 ± 0.004 | 0.502 ± 0.016 | 8 |
| **ALA-4** ($d=126$) | $\mathrm{ESS} \uparrow$ | 0.067 ± 0.001 | 0.053 ± 0.001 | 0.055 ± 0.003 | **0.094 ± 0.007** | 0.046 ± 0.014 | 8 |
| | $\mathcal{E}\text{-}\mathcal{W}_2 \downarrow$ | 1.545 ± 0.033 | 4.209 ± 0.066 | **0.686 ± 0.047** | 2.929 ± 0.068 | 1.068 ± 0.495 | 8 |
| | $\mathbb{T}\text{-}\mathcal{W}_2 \downarrow$ | 1.399 ± 0.039 | 1.435 ± 0.023 | **0.858 ± 0.077** | 1.094 ± 0.034 | 0.969 ± 0.067 | 8 |
| **ALA-6** ($d=189$) | $\mathrm{ESS} \uparrow$ | 0.042 ± 0.001 | 0.033 ± 0.001 | 0.060 ± 0.017 | **0.077 ± 0.007** | 0.034 ± 0.015 | 16 |
| | $\mathcal{E}\text{-}\mathcal{W}_2 \downarrow$ | 5.845 ± 0.101 | 10.140 ± 0.065 | **0.892 ± 0.311** | 1.211 ± 0.105 | 1.021 ± 0.239 | 16 |
| | $\mathbb{T}\text{-}\mathcal{W}_2 \downarrow$ | **1.120 ± 0.014** | 1.143 ± 0.039 | 1.256 ± 0.132 | 1.163 ± 0.112 | 1.431 ± 0.085 | 16 |

### High-Dimensional Image Benchmark Ablation

Evaluated on CelebA-64 ($d = 12,288$) for few-step likelihood estimation (bits per dimension, BPD) and generation quality (FID):

| Steps | Model Configuration | NLL (BPD) | Absolute Gap $|\Delta| \downarrow$ | Per-Sample Error $\mathrm{Err} \downarrow$ | FID $\downarrow$ |
|---|---|---|---|---|---|
| **1 Step** | Flow Map (No density head) | -69.83 | 71.58 | 71.64 | 12.96 |
| | F2D2 (Hutchinson distillation) | 1.64 | 0.11 | 0.53 | 6.94 |
| | **SCALLOP (CDM-v distillation)** | 1.60 | 0.15 | **0.17** | **6.91** |
| **2 Steps** | Flow Map (No density head) | -32.72 | 34.47 | 34.46 | 6.32 |
| | F2D2 (Hutchinson distillation) | 1.73 | 0.02 | 0.33 | 3.86 |
| | **SCALLOP (CDM-v distillation)** | 1.69 | 0.06 | **0.12** | **3.81** |
| **4 Steps** | Flow Map (No density head) | -14.89 | 16.64 | 16.59 | 4.04 |
| | F2D2 (Hutchinson distillation) | 1.75 | 0.00 | 0.24 | 2.75 |
| | **SCALLOP (CDM-v distillation)** | 1.75 | 0.00 | **0.12** | **2.70** |
| **8 Steps** | Flow Map (No density head) | -6.78 | 8.53 | 8.45 | 3.33 |
| | F2D2 (Hutchinson distillation) | 1.64 | 0.11 | 0.18 | 2.41 |
| | **SCALLOP (CDM-v distillation)** | 1.68 | 0.07 | **0.10** | **2.37** |

### Key Findings

- **Gradient Variance Reduction**: By removing Hutchinson trace noise, loss gradient variance decreases by nearly $100\times$, achieving faster training convergence and higher ESS asymptotes.
- **High-Dimensional Likelihood Accuracy**: On CelebA-64, SCALLOP cuts per-sample log-likelihood error $\mathrm{Err}$ from $0.53/0.33$ to $0.17/0.12$, verifying that vectorized matching captures local probability curvature.
- **Inference Throughput Scalability**: In Ramachandran torsion metric $\mathbb{T}\text{-}\mathcal{W}_2$, SCALLOP achieves top scores on ALA-3 (0.212) and ALA-6 (1.120). Supporting $10^4$ batch parallelization, SCALLOP runs $100\times$ faster than FALCON and $10\times$ faster than SBG normalizing flows.

## Highlights & Insights

- **Total Derivative Formulation for Likelihood Distillation**: Disentangles trajectory density growth into convective and explicit temporal score components, resolving both analytically via known Gaussian endpoints without backpropagation.
- **Vectorized Jacobian Diagonal Supervision**: Expands scalar divergences into coordinate-wise targets, enriching supervision signals and aligning architectural dimensionalities.
- **Unifying Expressivity and Sampling Speed in Boltzmann Generators**: Overcomes trade-offs between normalizing flow topological constraints and continuous flow ODE integration latencies.

## Limitations & Future Work

- **Dependence on Velocity Teacher Fidelity**: Theoretical guarantees assume accurate marginal velocity fields $v_t$; approximation errors in stage-one teachers propagate downstream.
- **Molecular Collision Mitigation**: Generating unconstrained structures in complex macromolecular assemblies still benefits from $8\sim 16$ refinement steps to smooth sterical clashes.
- **Local Geometric Relaxation**: Energy Wasserstein distance $\mathcal{E}\text{-}\mathcal{W}_2$ can be further enhanced via localized force-field post-relaxation.

## Related Work & Insights

- **vs. F2D2 (Ai et al., 2026)**: F2D2 relies on Hutchinson stochastic trace estimation; SCALLOP establishes analytical vectorized matching, reducing gradient variance by $100\times$.
- **vs. FALCON (Rehman et al., 2026)**: FALCON requires $\mathcal{O}(d^3)$ full Jacobian determinant calculations; SCALLOP decouples density evaluation into lightweight feedforward summations, achieving $100\times$ speedups.
- **vs. SBG (Tan et al., 2026a)**: Discrete normalizing flows in SBG suffer from constrained coupling architectures; SCALLOP leverages continuous DiT expressivity to improve torsion accuracy while executing $10\times$ faster.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates trace-free vectorized conditional divergence matching via trajectory total derivatives, resolving key theoretical barriers in flow likelihood estimation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations spanning four alanine polypeptide systems and high-dimensional CelebA image benchmarks with scaling ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Pristine mathematical formulations, comprehensive proofs, and clear structural exposition.
- Practical Value: ⭐⭐⭐⭐⭐ Provides an efficient, scalable foundation for few-step Boltzmann generation in molecular physics and material modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning Boltzmann Generators via Constrained Mass Transport](../../ICLR2026/physics/learning_boltzmann_generators_via_constrained_mass_transport.md)
- [\[NeurIPS 2026\] NAGO: Noise-Aware Generative Operator via Flow Matching](https://en.papernotes.org/NeurIPS2026/physics/nago_noise_aware_generative_operator_via_flow_matching/)
- [\[ICLR 2026\] Efficient Regression-based Training of Normalizing Flows for Boltzmann Generators](../../ICLR2026/physics/efficient_regression-based_training_of_normalizing_flows_for_boltzmann_generator.md)
- [\[NeurIPS 2026\] ClothTransformer: Unified Latent-Space Transformers for Scalable Cloth Simulation](https://en.papernotes.org/NeurIPS2026/physics/clothtransformer_unified_latent_space_transformers_for_scalable_cloth_simulation/)
- [\[NeurIPS 2026\] GIST: Gauge-Invariant Spectral Transformers for Scalable Graph Neural Operators](https://en.papernotes.org/NeurIPS2026/physics/gist_gauge_invariant_spectral_transformers_for_scalable_graph_neural_operators/)

</div>

<!-- RELATED:END -->
