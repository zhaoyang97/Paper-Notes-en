---
title: >-
  [Paper Note] Continuous-Time Distribution Matching for Few-Step Diffusion Distillation
description: >-
  [NeurIPS 2026][Model Compression][diffusion distillation] Addressing the rigid discrete anchoring and numerical truncation drift in conventional distribution matching distillation, this paper introduces Continuous-Time Distribution Matching (CDM), which employs dynamic continuous scheduling and velocity-driven off-trajectory extrapolation to achieve state-of-the-art 4-step image synthesis without any auxiliary GAN or reward models.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "diffusion distillation"
  - "distribution matching"
  - "continuous-time optimization"
  - "truncation error mitigation"
  - "few-step generation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/continuous_time_distribution_matching_for_few_step_diffusion_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/continuous_time_distribution_matching_for_few_step_diffusion_distillation/) for clean math rendering, diagrams, and cross-venue search.

# Continuous-Time Distribution Matching for Few-Step Diffusion Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06376](https://arxiv.org/abs/2605.06376)  
**Code**: [https://github.com/byliutao/cdm](https://github.com/byliutao/cdm)  
**Area**: Model Compression  
**Keywords**: diffusion distillation, distribution matching, continuous-time optimization, truncation error mitigation, few-step generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/continuous_time_distribution_matching_for_few_step_diffusion_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/continuous_time_distribution_matching_for_few_step_diffusion_distillation/)  

## TL;DR
Addressing the rigid discrete anchoring and numerical truncation drift in conventional distribution matching distillation, this paper introduces Continuous-Time Distribution Matching (CDM), which employs dynamic continuous scheduling and velocity-driven off-trajectory extrapolation to achieve state-of-the-art 4-step image synthesis without any auxiliary GAN or reward models.

## Background & Motivation
Diffusion and flow-matching models have established exceptional standards in text-to-image synthesis, but their sequential iterative sampling typically requires dozens to hundreds of network function evaluations (NFE), presenting a prohibitive latency bottleneck for practical applications. Among diverse acceleration schemes, score-based distribution matching distillation—exemplified by DMD and DMD2—has emerged as a prominent paradigm by matching the student's output distribution directly with the teacher's target distribution via reverse Kullback-Leibler (KL) divergence. However, existing DMD methods universally enforce strict alignment between the simulated training trajectory and the target few-step inference schedule, confining backward simulation exclusively to a sparse set of fixed discrete timesteps.

This strict discrete formulation imposes severe structural handicaps. First, the complete absence of intermediate supervision across continuous intervals forces the student network to fit an unsmooth and erratic velocity field. Second, the mode-seeking nature of reverse KL divergence predisposes the model to severe mode collapse, visual oversmoothing, and fidelity degradation, forcing prior systems to introduce complex auxiliary components such as GAN discriminators or multi-modal preference reward models to restore fine-grained textures. Furthermore, in few-step Euler integration, large discretization steps inherently incur heavy truncation errors, causing sampling trajectories to drift off the true data manifold.

The authors challenge the dogma that distillation trajectories must strictly mirror inference discrete anchors. They reveal that distribution matching is inherently schedule-independent, and that the distribution matching (DM) loss is not merely an auxiliary regularizer but the core engine capturing the teacher's unguided marginal distribution. **The core idea is to migrate the distribution matching framework entirely into a continuous optimization domain, combining a dynamic continuous time schedule with a velocity-driven off-trajectory alignment loss (CDM Loss) to actively correct numerical truncation drift and regularize the velocity field across continuous time.**

## Method

### Overall Architecture
CDM fundamentally elevates discrete distribution matching into a unified continuous-time optimization framework. The pipeline operates on the student's continuous velocity field. During each backward simulation iteration, the framework samples a dynamic, variable-length sequence of continuous timesteps rather than fixed discrete anchors. Along this trajectory, intermediate noisy latents are extracted to evaluate both the on-trajectory Classifier-Free Guidance Augmentation (CA) loss and the Distribution Matching (DM) loss. To suppress the large discretization errors that arise during few-step sampling, CDM performs a first-order Euler extrapolation along the student's predicted velocity field to probe off-trajectory latents, enforcing localized, self-consistent continuous-time distribution matching (CDM Loss).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian Noise<br/>x_t1 ~ N(0, I)"] --> B["Dynamic Continuous Time Schedule<br/>simulate random length N & continuous sequence"]
    B --> C["On-Trajectory Intermediate Latent Extraction<br/>sampled anchor x_ti"]
    C --> D["On-Trajectory Decoupled Optimization<br/>dual-driven by CA Loss & DM Loss"]
    C --> E["Velocity-Driven Extrapolation & Off-Trajectory Alignment<br/>step along predicted velocity to x_ti' & apply CDM Loss"]
    D --> F["Joint Student Velocity Field Parameter Update<br/>L = L_CA + L_DM + L_CDM"]
    E --> F
    F --> G["High-Fidelity 4-Step Discriminator-Free Synthesis"]
```

### Key Designs

**1. Dynamic Continuous Time Schedule: Decoupling from Inference Anchors to Smooth the Full-Domain Velocity Field**

Conventional DMD2 paradigms strictly constrain backward simulation to predefined discrete inference steps $\mathcal{S}_{\mathrm{infer}}=\{t_1, \dots, t_N\}$, which fragments the student's continuous trajectory optimization. CDM breaks this restriction by dynamically sampling the simulation length $N \sim \mathcal{U}\{1, N_{\max}\}$ and generating a strictly decreasing continuous sequence $1 = t_1 > t_2 > \dots > t_N > 0$ at each training iteration. This dynamic formulation brings two substantial benefits: the randomized length exposes the student to diverse trajectory granularities, while drawing anchors from $(0, 1]$ harmonizes the student's states with the teacher's continuous perturbation domain. Derived via Tweedie's formula under flow-matching interpolation, the gradient of the distribution matching loss acts continuously across the full time domain:

$$\nabla_{\theta}\mathcal{L}_{\mathrm{DM}}=-w_{\tilde{\tau}}\frac{\tilde{\tau}^{2}}{1-\tilde{\tau}}\left(\frac{\partial\mathcal{D}_{\theta}(\mathbf{x}_{t_{i}},t_{i},\mathbf{c})}{\partial\theta}\right)^{\!\top}\left(\nabla_{\mathbf{z}_{\tilde{\tau}}}\log p_{\mathrm{real}}(\mathbf{z}_{\tilde{\tau}}|\mathbf{c})-\nabla_{\mathbf{z}_{\tilde{\tau}}}\log p_{\mathrm{fake}}(\mathbf{z}_{\tilde{\tau}}|\mathbf{c})\right)$$

where $w_{\tilde{\tau}}$ is a dynamic magnitude normalizer, $\mathcal{D}_{\phi}$ is the frozen real teacher, and $\mathcal{D}_{\psi}$ is the online-updated fake teacher. In expectation, this continuous schedule enforces uniform convergence of the student's marginal distribution toward the data manifold across the entire continuous interval.

**2. Velocity-Driven Extrapolation & Off-Trajectory Alignment: Mitigating Few-Step Truncation Drift**

While dynamic continuous scheduling provides dense anchor coverage, it does not directly penalize high-frequency fluctuations in the velocity field between adjacent steps. In few-step generation, the local truncation error of a single Euler integration step scales as $\mathcal{O}((\Delta t)^{2}\sup_{\tau}\|dv_{\theta}/d\tau\|)$, directly governed by the velocity field's material derivative $dv_{\theta}/d\tau$. To counter this error accumulation, CDM probes off-trajectory states by taking an explicit first-order Euler extrapolation step along the student's predicted velocity $v_{t_i} = v_{\theta}(\mathbf{x}_{t_i}, t_i, \mathbf{c})$ toward an independently sampled continuous time $t_i^{\prime} \sim \mathcal{U}(0, 1]$:

$$\mathbf{x}_{t_{i}^{\prime}} = \mathbf{x}_{t_{i}} + (t_{i}^{\prime} - t_{i}) v_{t_{i}}$$

Because the probability flow ODE trajectory is curved, the extrapolated state $\mathbf{x}_{t_i^{\prime}}$ deviates from the ideal trajectory. The student model produces a localized clean data estimate $\hat{\mathbf{x}}_0^{(i^{\prime})} = \mathcal{D}_{\theta}(\mathbf{x}_{t_i^{\prime}}, t_i^{\prime}, \mathbf{c})$ at this off-trajectory point, which is re-noised to $\hat{\tau} \sim \mathcal{U}(0, 1]$ to form $\mathbf{z}_{\hat{\tau}}$. The resulting continuous-time distribution matching loss is formulated as:

$$\mathcal{L}_{\mathrm{CDM}}=\frac{1}{2}\left\|\mathcal{D}_{\theta}(\mathbf{x}_{t_{i}^{\prime}},t_{i}^{\prime},\mathbf{c})-\operatorname{sg}\Bigl[\mathcal{D}_{\theta}(\mathbf{x}_{t_{i}^{\prime}},t_{i}^{\prime},\mathbf{c})+w_{\hat{\tau}}\left(\mathcal{D}_{\phi}(\mathbf{z}_{\hat{\tau}},\hat{\tau},\mathbf{c})-\mathcal{D}_{\psi}(\mathbf{z}_{\hat{\tau}},\hat{\tau},\mathbf{c})\right)\Bigr]\right\|_{2}^{2}$$

By constraining the finite difference $(v_{\theta}(\mathbf{x}_{t_i^{\prime}}, t_i^{\prime}) - v_{\theta}(\mathbf{x}_{t_i}, t_i)) / (t_i^{\prime} - t_i)$ to mimic the teacher's smooth material derivative $dv_{\phi}/d\tau$, CDM explicitly suppresses the supremum bound $M_2$, equipping the student with self-correcting dynamics that pull drifted paths back onto the true manifold.

**3. Decoupled Distribution Matching: Establishing Unbiased Marginal Alignment and Semantic Guidance**

Challenging prior perspectives that treated the DM loss merely as an auxiliary stabilizer, the authors demonstrate that training a student solely with the DM loss causes it to closely mirror the teacher's CFG-free unguided marginal distribution. This confirms that the DM loss is the substantive engine dictating generative fidelity, while the CA loss acts as an implicit classifier pushing latents along $\nabla_{\mathbf{z}_\tau} \log p_{\mathrm{real}}(\mathbf{c}|\mathbf{z}_\tau)$ toward text-aligned modes. CDM seamlessly fuses both objectives with the off-trajectory objective into $\mathcal{L} = \mathcal{L}_{\mathrm{CA}} + \mathcal{L}_{\mathrm{DM}} + \mathcal{L}_{\mathrm{CDM}}$. This tripartite synergy regularizes the velocity field on- and off-trajectory while preserving text alignment, achieving sharp visual synthesis without requiring adversarial discriminators or external reward models.

### Loss & Training
The complete training pipeline follows a unified three-stage optimization loop:
1. **Backward Simulation & Shared Latent Sampling**: Starting from standard Gaussian noise, the student runs $N$ Euler steps along the dynamically generated continuous schedule. A single intermediate anchor index $i \sim \mathcal{U}\{1, \dots, N\}$ is uniformly sampled, and the intermediate latent $\mathbf{x}_{t_i}$ is shared across all three distillation objectives for maximum computational efficiency.
2. **Fake Teacher Update**: The fake teacher $\psi$ tracks the student's output distribution using a standard flow-matching loss on the re-noised one-step student estimate. Following the Two Time-scale Update Rule (TTUR), the fake teacher is updated twice per student generator step with a learning rate of $5 \times 10^{-6}$.
3. **Student Network Update**: The student parameters $\theta$ are optimized using AdamW with equal loss weighting, learning rate $1 \times 10^{-5}$, weight decay 0.001, batch size 128 (SD3-Medium) or 64 (Longcat-Image), CFG scale $\alpha = 7.0$, and $N_{\max} = 28$ over 4K iterations on 16 A100 GPUs.

## Key Experimental Results

### Main Results
The primary experiments are conducted on SD3-Medium and Longcat-Image at $1024 \times 1024$ resolution. Models are evaluated on 2K test prompts from PickScore and 1K prompts from DPG-Bench across Aesthetic Score (AES), PickScore, HPSv3, and CLIPScore. All few-step distillation methods are evaluated at 4 NFE (except Hyper-SD at 8 NFE).

| Dataset / Backbone | Metric | Ours (CDM, 4-step) | Prev. SOTA (D-DMD*, 4-step) | Teacher Baseline (Base, 100-step) | Gain / Relative Performance |
|---|---|---|---|---|---|
| SD3-Medium | Aesthetic ↑ | **6.075** | 6.038 | 5.885 | +0.037 over D-DMD; visibly outperforms 100-step teacher |
| SD3-Medium | DPGBench ↑ | **85.26** | 84.52 | 85.04 | Surpasses 100-step teacher (+0.22) |
| SD3-Medium | PickScore ↑ | **21.95** | 21.85 | 21.73 | Achieves highest human preference score |
| SD3-Medium | HPSv3 ↑ | **9.561** | 9.176 | 8.189 | Substantial +0.385 jump over D-DMD; beats teacher by +1.372 |
| SD3-Medium | CLIPScore ↑ | 27.98 | 27.69 | **28.60** | Highly competitive text-image alignment |
| Longcat-Image | Aesthetic ↑ | **5.919** | 5.782 | 5.926 | On par with 100-step teacher |
| Longcat-Image | DPGBench ↑ | **88.35** | 88.04 | 87.08 | Exceeds 100-step teacher (+1.27) |
| Longcat-Image | HPSv3 ↑ | **10.65** | 9.629 | 9.450 | Remarkable +1.021 improvement over prior state of the art |

### Ablation Study
Ablation experiments on SD3-Medium at 4 NFE systematically dissect the contribution of individual loss terms and architectural design choices:

| Config | AES ↑ | DPG ↑ | PickScore ↑ | HPSv3 ↑ | CLIP ↑ | Note |
|---|---|---|---|---|---|---|
| **Full Model (Full CDM)** | **6.075** | **85.26** | **21.95** | **9.561** | **27.98** | Optimal balance across all metrics |
| w/o $\mathcal{L}_{\mathrm{CA}}$ | 5.861 | 72.87 | 21.05 | 8.128 | 24.78 | Severe semantic collapse without CFG guidance |
| w/o $\mathcal{L}_{\mathrm{DM}}$ | 6.016 | 84.57 | 21.75 | 8.954 | 27.66 | Noticeable drop in perceptual score (-0.607 HPSv3) |
| w/o $\mathcal{L}_{\mathrm{CDM}}$ | 6.067 | 85.12 | 21.85 | 9.153 | 27.91 | Detail degradation due to unconstrained truncation drift |
| Design: Fixed Schedule | 6.051 | 83.84 | 21.89 | 9.482 | 27.75 | Discrete schedule hurts generalization; DPG drops 1.42 |
| Design: On-Trajectory Only (no perturb.) | 6.027 | 84.43 | 21.94 | 9.374 | 27.90 | Lacks off-trajectory error correction |
| Design: Gaussian Perturbation | 6.040 | 84.65 | 21.92 | 9.516 | 27.88 | Random Gaussian noise fails to capture ODE drift |
| Design: Full-trajectory $\hat{\mathbf{x}}_0$ Target | 6.026 | 85.14 | 21.92 | 9.346 | 27.97 | Error accumulation over long simulation horizon |

### Key Findings
- **Essential Loss Triad**: Optimizing with $\mathcal{L}_{\mathrm{CA}}$ alone triggers complete structural collapse (DPG drops to 3.45, HPSv3 to -10.15), while using only distribution matching losses ($\mathcal{L}_{\mathrm{DM}}$ or $\mathcal{L}_{\mathrm{CDM}}$) severely degrades text alignment (CLIP ~24.78). Combining all three terms delivers mutually reinforcing gains.
- **Velocity Extrapolation Outperforms Noise Injection**: Ablations confirm that injecting ad-hoc Gaussian noise fails to represent actual numerical truncation drift. Only linear extrapolation guided by the student's predicted velocity faithfully simulates off-trajectory deviations.
- **Robust Multi-Step Generalization**: Because the velocity field is continuously regularized over $(0, 1]$, the distilled CDM checkpoint seamlessly generalizes across $NFE \in \{3, 4, 6, 8\}$ without retraining, with image sharpness and fidelity scaling monotonically with step count.

## Highlights & Insights
- **Decoupled Continuous-Time Paradigm**: Overturns the long-held premise that distillation trajectories must mirror discrete inference steps, showing that continuous scheduling naturally fosters smoother velocity fields and superior cross-step transferability.
- **Material Derivative Bounding via Extrapolation**: Grounds the mitigation of Euler truncation errors in formal numerical analysis, using first-order velocity extrapolation to penalize trajectory divergence and bound the material derivative $dv_{\theta}/d\tau$.
- **Adversarial-Free High-Fidelity Distillation**: Reclaims fine textures and sharp contours without relying on fragile GAN discriminators or cumbersome reward models, establishing a clean, mathematically principled distillation pipeline.

## Limitations & Future Work
- **Increased Training Overhead**: Due to longer average simulation trajectories under dynamic scheduling and the extra forward pass required for extrapolated off-trajectory states, CDM incurs roughly $1.8\times$ the training time of D-DMD (while maintaining identical inference latency and memory).
- **Inherent Teacher Upper Bound**: Because distribution supervision is anchored to the teacher model's score, failure modes or poorly represented compositional prompts inherent to the teacher cannot be spontaneously resolved through distillation.
- **Domain Scope**: The current validation is focused on text-to-image synthesis on SD3-Medium and Longcat-Image; extending the framework to video generation and text-guided image editing warrants further investigation.

## Related Work & Insights
- **vs DMD / DMD2**: DMD and DMD2 optimize exclusively on fixed discrete anchors and heavily depend on adversarial losses to sustain sharp textures. CDM replaces adversarial objectives with continuous scheduling and velocity-driven extrapolation, achieving superior perceptual fidelity under a cleaner loss formulation.
- **vs Consistency Models (CD / CTM)**: Consistency distillation enforces self-consistency maps directly to the data manifold, whereas CDM maintains the deterministic flow-matching trajectory dynamics, bypassing the training variance often encountered in consistency modeling.
- **vs D-DMD**: While D-DMD pioneered the decoupling of CA and DM losses, it remained confined to discrete schedules. CDM expands the framework into the continuous domain with off-trajectory self-correction, raising HPSv3 from 9.176 to 9.561 on SD3-Medium.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering continuous-time formulation for distribution matching with an elegant velocity extrapolation design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across SD3 and Longcat-Image with extensive ablations and mathematical derivations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative connecting numerical ODE analysis with generative score matching.
- Value: ⭐⭐⭐⭐⭐ Delivers an adversarial-free, highly practical recipe for state-of-the-art few-step diffusion distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Distribution Matching Distillation without Fake Score Network](distribution_matching_distillation_without_fake_score_network.md)
- [\[CVPR 2026\] Phased DMD: Few-step Distribution Matching Distillation via Score Matching within Subintervals](../../CVPR2026/model_compression/phased_dmd_few-step_distribution_matching_distillation_via_score_matching_within.md)
- [\[ECCV 2026\] Cross-Resolution Distribution Matching for Diffusion Distillation](https://en.papernotes.org/ECCV2026/model_compression/cross-resolution_distribution_matching_for_diffusion_distillation/)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)
- [\[NeurIPS 2026\] diffusion fine-tuning with rewarded moment matching distillation](diffusion_fine_tuning_with_rewarded_moment_matching_distillation.md)

</div>

<!-- RELATED:END -->
