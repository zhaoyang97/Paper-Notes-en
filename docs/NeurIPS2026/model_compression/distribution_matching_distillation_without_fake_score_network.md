---
title: >-
  [Paper Note] Distribution Matching Distillation without Fake Score Network
description: >-
  [NeurIPS 2026][Model Compression][Diffusion Distillation] Eliminates the auxiliary fake-score tracking network in DMD by replacing it with a generator-induced endpoint pseudo-velocity surrogate, achieving state-of-the-art 2-step ImageNet synthesis with lower memory and faster convergence.
tags:
  - NeurIPS 2026
  - Model Compression
  - Diffusion Distillation
  - Flow Matching
  - Distribution Matching
date: 2026-10-29
content_hash: 167c5cfc4cb12f6f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/distribution_matching_distillation_without_fake_score_network/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/distribution_matching_distillation_without_fake_score_network/) for clean math rendering, diagrams, and cross-venue search.

# Distribution Matching Distillation without Fake Score Network

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19256](https://arxiv.org/abs/2605.19256)  
**OpenReview**: [https://openreview.net/forum?id=b7mPyu8rgW](https://openreview.net/forum?id=b7mPyu8rgW)  
**Area**: Model Compression  
**Keywords**: diffusion distillation, flow maps, distribution matching, fake velocity surrogate, tracker-free distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/distribution_matching_distillation_without_fake_score_network/](https://en.papernotes.org/NeurIPS2026/model_compression/distribution_matching_distillation_without_fake_score_network/)  

## TL;DR
To address the severe memory and optimization overhead of auxiliary fake-score networks in Distribution Matching Distillation (DMD), FSF-DMD leverages the endpoint pseudo-velocity of flow-map generators as a direct analytical surrogate for fake velocity, achieving superior 2-step ImageNet synthesis with reduced training cost across both distillation and from-scratch settings.

## Background & Motivation
Diffusion models and flow matching frameworks achieve extraordinary generative fidelity through multi-step numerical integration along probability-flow ordinary differential equations (PF-ODEs), but their high inference latency hinders real-time deployment. Accelerating generation typically relies on two complementary paradigms: forward-divergence flow-map models (such as consistency models and MeanFlow), which integrate ODE trajectories from data samples to guarantee mode-covering behavior, and reverse-divergence distribution matching distillation (DMD), which forces generated samples to match real score fields to achieve mode-seeking sharpness. Recent high-performance distillers often combine both objectives to strike a balance between coverage and quality.

However, standard DMD formulations strictly depend on an auxiliary fake-score or fake-velocity network to track the rapidly evolving generative distribution during training. Maintaining this secondary network introduces substantial GPU memory overhead and exacerbates training instability, often necessitating fragile two-time-scale update rules (TTUR), extra discriminator GAN branches, or ad-hoc parameter-blending heuristics. When the generator updates quickly, the auxiliary network struggles to track the shifting distribution within a bounded update budget, creating a fundamental synchronization bottleneck.

This work asks whether an explicit tracker network is truly necessary when the generator itself possesses a flow-map structure. The authors observe that under the PF-ODE coupling, the invertibility and injectivity of flow maps collapse the posterior distribution of clean data into a point mass. Consequently, the conditional fake velocity reduces analytically to the generator's own endpoint pseudo-velocity. **The core idea is to substitute the explicit fake-score network with the generator-induced endpoint pseudo-velocity surrogate, enabling tracker-free, self-synchronized reverse-divergence distillation without external architectural overhead.**

## Method

### Overall Architecture
FSF-DMD unifies forward consistency distillation $\mathcal{L}_{\mathrm{CD}}$ and reverse distribution matching distillation $\mathcal{L}_{\mathrm{FSF\text{-}DMD}}$ into an integrated objective without auxiliary networks. In each iteration, Gaussian noise is fed into the flow-map generator to synthesize clean samples via multi-step Euler integration. Perturbed samples are then constructed via independent noise injection. A frozen teacher network computes the real velocity field, while the current generator directly evaluates its endpoint pseudo-velocity to serve as the fake velocity surrogate. The resulting velocity discrepancy is backpropagated through a stop-gradient operator to update the generator.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input noise and class condition"] --> B["Stage 1: Flow-map few-step rollout<br/>Euler accumulation generates sample"]
    B --> C["Stage 2: Consistency distillation anchor<br/>JVP ensures flow-map geometry"]
    B --> D["Perturb generated samples<br/>Independent noise injection"]
    D --> E["Stage 3: Generator endpoint pseudo-velocity<br/>Evaluates fake velocity without auxiliary net"]
    D --> F["Frozen teacher network<br/>Evaluates target velocity field"]
    E --> G["Velocity discrepancy & dynamic scaling<br/>Constructs tracker-free DMD signal"]
    F --> G
    G --> H["Stage 4: Flow-map-consistent backward simulation<br/>Stop-gradient trajectory loss"]
    C --> I["Joint gradient descent updates generator"]
    H --> I
```

### Key Designs

**1. Generator-Induced Endpoint Pseudo-Velocity Surrogate: Eliminating the Explicit Tracker Network**

In standard DMD, the auxiliary fake velocity network $v_\psi$ tries to fit the conditional expectation $v_{\mathrm{fake}}(\hat{x}_t; t) = \mathbb{E}_{\hat{x}|\hat{x}_t}[t^{-1}(\hat{x}_t - \hat{x})]$. When the perturbation is independent of the generator input, the posterior $p(\hat{x}|\hat{x}_t)$ requires intractable integration over the entire prior space. Under the flow-map structure where perturbed particles satisfy the PF-ODE inverse flow $\hat{x}_t = f(\hat{x}; 0, t)$, the Lipschitz continuity of marginal velocities guarantees trajectory injectivity and invertibility. Hence, the posterior collapses strictly to a Dirac delta distribution $p(\hat{x}|\hat{x}_t) = \delta(\hat{x} - f(\hat{x}_t; t, 0))$, yielding an exact closed-form expectation:
$$v_{\mathrm{fake}}(\hat{x}_t; t) = \frac{\hat{x}_t - f(\hat{x}_t; t, 0)}{t} = F_\theta(\hat{x}_t; t, 0)$$
where $F_\theta(\hat{x}_t; t, 0)$ is the generator's pseudo-velocity mapping state $\hat{x}_t$ at time $t$ to endpoint $0$. FSF-DMD adopts this endpoint pseudo-velocity as a direct surrogate for the fake velocity, eliminating secondary networks and tracking loops entirely. Because this surrogate is queried directly from the current generator, it reflects distributional updates instantaneously without lag or TTUR tuning.

**2. Consistency Distillation Regularization: Preserving Structural Integrity**

The validity of the endpoint pseudo-velocity as a surrogate relies entirely on the generator conforming to a valid flow-map structure $f_\theta(x_t; t, s) = x_t + (s-t)F_\theta(x_t; t, s)$. Optimizing the distribution matching objective in isolation quickly destabilizes the flow field and breaks this premise. FSF-DMD counterbalances this by jointly training the generator with consistency distillation $\mathcal{L}_{\mathrm{CD}}$ without any adversarial discriminator:
$$\mathcal{L}_{\mathrm{CD}} = \mathbb{E}_{x,z,t,s} \left[ w_{t,s} \left\| F_\theta(x_t; t, s) - \mathrm{sg}\left[ v_\Phi(x_t; t) + (s-t)\frac{d}{dt}F_\theta(x_t; t, s) \right] \right\|_2^2 \right]$$
The total time derivative $\frac{d}{dt}F_\theta$ is evaluated via Jacobian-Vector Products (JVP) using finite differences. This forward-divergence anchor maintains the global trajectory geometry, ensuring the endpoint evaluation remains a trustworthy proxy for reverse divergence while providing robust mode-covering guidance.

**3. Flow-Map-Consistent Backward Simulation: Bridging the Train-Inference Discrepancy**

During inference, few-step generation accumulates discrete Euler increments: $\hat{x} = z - \frac{1}{N}\sum_{i=1}^N F_\theta(\hat{x}_{i/N}; \frac{i}{N}, \frac{i-1}{N})$. Conventional DMD2 backward simulation is tailored to discrete denoising transitions and mismatches the continuous integral formulation of flow maps. FSF-DMD introduces a flow-map-consistent simulation by applying stop-gradients to intermediate states, yielding an equivalent end-to-end average pseudo-velocity $\tilde{F}_\theta(z; 1, 0) = \frac{1}{M}\sum_{i=1}^M F_\theta(\mathrm{sg}[\hat{x}_{i/M}]; \frac{i}{M}, \frac{i-1}{M})$. The resulting few-step distillation objective is formulated as:
$$\mathcal{L}_{\mathrm{FSF\text{-}DMD}}(\tilde{F}, \Phi) = \mathbb{E}_{z,t} \left[ w_t \left\| \tilde{F}_\theta(z; 1, 0) - \mathrm{sg}\left[ \tilde{F}_\theta(z; 1, 0) - \Delta_{\tilde{F},\Phi}(\hat{x}_t, t) \right] \right\|_2^2 \right]$$
where $\Delta_{\tilde{F},\Phi}(\hat{x}_t, t) = F_\theta(\hat{x}_t; t, 0) - v_\Phi(\hat{x}_t; t)$. Combined with dynamic loss weighting $w_t = |\tilde{F}_\theta(z; 1, 0) - v_\Phi(\hat{x}_t; t)|^{-1}$ and timestep shifting, this design eliminates cumulative step error in multi-step generation.

**4. Self-Teacher Mechanism: Reverse-Divergence Correction from Scratch**

Under MeanFlow parameterization, the pseudo-velocity naturally recovers instantaneous velocity at the diagonal limit: $F_\theta(x_t; t, t) \approx v_t^*(x_t)$. FSF-DMD exploits this property to eliminate the external teacher entirely in training-from-scratch scenarios. Substituting $v_\Phi$ with the network's own diagonal self-prediction yields the self-introspective residual:
$$\Delta_F(\hat{x}_t, t) = F_\theta(\hat{x}_t; t, 0) - F_\theta(\hat{x}_t; t, t)$$
Paired with consistency training $\mathcal{L}_{\mathrm{CT}}$, the model trains from random initialization without any pretrained teacher checkpoint, learning flow maps while simultaneously receiving internal mode-seeking corrections.

### Loss & Training
The complete distillation objective combines consistency distillation and tracker-free distribution matching:
$$\mathcal{L}_{\mathrm{distill}} = \mathcal{L}_{\mathrm{CD}} + \lambda \mathcal{L}_{\mathrm{FSF\text{-}DMD}}(\tilde{F}, \Phi)$$
Hyper-parameters default to $\lambda = 0.05$, $w_{t,s} = \cos(t)$, and timestep shifting parameter $\gamma = 10.0$. Training uses the NorMuon optimizer with a constant learning rate of $5\times 10^{-4}$, batch size 128, and BF16 mixed precision on LightningDiT-B/1 (133.8M parameters), computing JVP via finite differences with $\epsilon = 0.005$.

## Key Experimental Results

### Main Results
Evaluations on ImageNet-1K $256\times 256$ measure generation quality under 2-step sampling ($N=2$) and training efficiency.

| Method | VRAM (GB) | Training Speed (sec/step) | Peak Step | 2-step FID50K (↓) | Inception Score (↑) |
|---|---|---|---|---|---|
| Pretrained Flow Map (iMF-B/1) | - | - | - | 9.10 | 148.71 |
| Teacher Velocity Network (8 steps) | - | - | - | 8.54 | - |
| Consistency Distillation (Sabour et al.) | 47 | 0.23 | 36K | 6.06 | 188.90 |
| DMD2 (TTUR=1:5 + GAN) | 60 | 1.46 | 15K | 4.18 | 237.12 |
| DMD2 + IDA Update | 60 | 1.46 | 12K | 4.20 | 244.09 |
| DMD2 + $\mathcal{L}_{\mathrm{CD}}$ | 76 | 2.16 | 54K | 4.67 | 221.87 |
| **FSF-DMD (Ours, M=1 Single-step)** | **49** | **0.31** | **3K** | **3.96** | **207.83** |
| **FSF-DMD (Ours, M=2 Multi-step)** | **52** | **0.38** | **4K** | **3.85** | **262.50** |

Evaluating under relaxed flow-matching initialization and training-from-scratch setups:

| Setup / Initialization | Method | Training Steps | FID50K (↓) | Inception Score (↑) |
|---|---|---|---|---|
| Flow-Matching Init | Consistency Distillation | 19K | 5.53 | 280.90 |
| Flow-Matching Init | DMD2 (TTUR=1:5) | 3K | 5.53 | 287.33 |
| Flow-Matching Init | DMD2 + $\mathcal{L}_{\mathrm{CD}}$ | 33K | 4.90 | 262.03 |
| Flow-Matching Init | **FSF-DMD (Ours)** | **8K** | **4.70** | **246.01** |
| Random Init (From Scratch) | iMF Baseline | 400K | 9.10 | 148.71 |
| Random Init (From Scratch) | iMF + DMD (TTUR=1:5) | 400K | 13.38 | 138.80 |
| Random Init (From Scratch) | iMF + TwinFlow | 400K | 12.17 | 144.26 |
| Random Init (From Scratch) | RCGM + TwinFlow | 400K | 22.58 | 106.04 |
| Random Init (From Scratch) | **FSF-DMD (Ours, Self-Teacher)** | **400K** | **6.35** | **194.91** |

### Ablation Study

| Distillation Variant & Component | FID50K | Note |
|---|---|---|
| Consistency Distillation Baseline ($\mathcal{L}_{\mathrm{CD}}$) | 6.06 | Lacks distribution-level correction |
| + FSF-DMD Basic Surrogate (Eq. 14, $M=1$) | 5.70 | Endpoint pseudo-velocity introduces mode-seeking signal |
| + Backward Simulation (DMD2 style, $M=2$) | 5.81 | Standard DMD2 simulation mismatches flow-map Euler integration |
| + Flow-Map Backward Simulation (Eq. 22, $M=2$) | 5.34 | Aligns simulation with flow-map continuous trajectory |
| + Dynamic Weighting & Timestep Shifting ($\lambda=0.05, \gamma=10$) | 4.45 | Adaptive gradient scaling stabilizes optimization |
| + Random Time Masking ($s \leftarrow t$, Full Model) | **3.85** | Anchors instantaneous velocity field, optimal performance |
| Full Model with Single-step Simulation ($M=1$) | 3.96 | Minimal degradation thanks to semigroup property |
| DMD2 with Single-step Simulation | 4.78 | Severe degradation without flow-map semigroup structure |

### Key Findings
- **Training Efficiency and Peak Step**: FSF-DMD reaches its peak FID of 3.85 at only 4K training steps, nearly 4x faster than DMD2 (15K steps). Memory consumption drops from 60 GB to 52 GB, and step latency falls from 1.46s to 0.38s (3.8x speedup).
- **Semigroup Property Robustness**: Reducing simulation steps from $M=2$ to $M=1$ only causes a minor FID change from 3.85 to 3.96 in FSF-DMD, whereas DMD2 degrades drastically from 4.18 to 4.78. Flow maps satisfy the semigroup composition $f(x_t; t, s) = f(f(x_t; t, r); r, s)$, allowing single-step simulation to reliably approximate multi-step rollouts.
- **Superior Stability From Scratch**: In training-from-scratch experiments, standard DMD degrades significantly (FID 13.38), and TwinFlow achieves 12.17. FSF-DMD reaches 6.35 FID, demonstrating that using the generator's own diagonal velocity as a self-teacher provides consistent mode-seeking feedback without capacity dilution.

## Highlights & Insights
- **Analytical Equivalence via PF-ODE**: Revealing that under flow-map ODE coupling, the posterior distribution collapses to a Dirac delta makes the endpoint pseudo-velocity an exact analytical substitute for fake velocity, avoiding secondary network training entirely.
- **Zero Capacity Overhead**: Unlike TwinFlow, which forces the network to learn a secondary fake-velocity prediction task with inverted timestamps, FSF-DMD evaluates the existing generative head directly at endpoint $0$, dedicating full network capacity to image generation.
- **Generalizable ODE Acceleration Paradigm**: The surrogate mechanism is broadly applicable across continuous-time consistency models, flow matching architectures, and other systems governed by deterministic transport ODEs.

## Limitations & Future Work
- **Strict Dependence on Flow-Map Geometry**: The theoretical derivation assumes that the generator respects flow-map dynamics. If the forward consistency objective is omitted or improperly tuned, the endpoint pseudo-velocity ceases to be an accurate surrogate.
- **Evaluation Limited to Medium-Scale Benchmarks**: Experiments are currently conducted on ImageNet-1K at $256\times 256$ with DiT-Base; scaling to billion-parameter text-to-image models (e.g., FLUX, SD3) remains to be demonstrated.
- **Numerical Solver Compatibility**: The current framework relies on first-order Euler integration; adapting the surrogate formulation to higher-order ODE solvers (e.g., Heun, Runge-Kutta) warrants further study.

## Related Work & Insights
- **vs DMD / DMD2**: DMD2 requires a secondary network $v_\psi$ trained with extra flow-matching steps alongside TTUR scheduling and GAN losses. FSF-DMD proves that for flow-map models, this auxiliary network is mathematically redundant, achieving lower FID with higher throughput.
- **vs TwinFlow**: TwinFlow removes the secondary network by assigning an adversarial fake-velocity task to the generator using negative timesteps. FSF-DMD avoids multi-task interference by reusing the generator's native endpoint mapping.
- **vs rCM / SenseFlow**: rCM introduces tangent normalization, which adds computational overhead and degrades flow-map consistency in DiT; SenseFlow relies on explicit parameter blending (IDA) and foundation-model discriminators. FSF-DMD achieves cleaner end-to-end distillation with a self-contained surrogate.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical proof demonstrating that flow-map endpoint velocity collapses into an exact fake-velocity surrogate.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorously evaluated across flow-map init, flow-matching init, and from-scratch settings, though lacking large-scale text-to-image experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, clean motivation, and thorough ablation studies.
- Value: ⭐⭐⭐⭐⭐ Significantly lowers the memory barrier and engineering complexity of few-step diffusion distillation pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Continuous-Time Distribution Matching for Few-Step Diffusion Distillation](continuous_time_distribution_matching_for_few_step_diffusion_distillation.md)
- [\[CVPR 2026\] Phased DMD: Few-step Distribution Matching Distillation via Score Matching within Subintervals](../../CVPR2026/model_compression/phased_dmd_few-step_distribution_matching_distillation_via_score_matching_within.md)
- [\[NeurIPS 2026\] diffusion fine-tuning with rewarded moment matching distillation](diffusion_fine_tuning_with_rewarded_moment_matching_distillation.md)
- [\[ECCV 2026\] Cross-Resolution Distribution Matching for Diffusion Distillation](https://en.papernotes.org/ECCV2026/model_compression/cross-resolution_distribution_matching_for_diffusion_distillation/)
- [\[ICLR 2026\] Distillation of Large Language Models via Concrete Score Matching](../../ICLR2026/model_compression/distillation_of_large_language_models_via_concrete_score_matching.md)

</div>

<!-- RELATED:END -->
