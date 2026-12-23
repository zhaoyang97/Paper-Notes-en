---
title: >-
  [Paper Note] DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Models] DiffRatio eliminates the dual-score estimation bias in traditional score-based distillation by directly estimating the score difference between student and data distributions via the gradient of a learned time-conditioned log density ratio, achieving SOTA teacher-free one-step generation on CIFAR-10 and ImageNet alongside test-time parallel importance resampling.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Diffusion Models"
  - "One-Step Generation"
  - "Density Ratio Estimation"
  - "Variational Score Distillation"
  - "Inference-Time Parallel Scaling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/diffratio_training_one-step_diffusion_models_without_teacher_supervision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/diffratio_training_one-step_diffusion_models_without_teacher_supervision/) for clean math rendering, diagrams, and cross-venue search.

# DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision

**Conference**: NeurIPS 2026  
**arXiv**: [2502.08005](https://arxiv.org/abs/2502.08005)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, One-Step Generation, Density Ratio Estimation, Variational Score Distillation, Inference-Time Parallel Scaling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/diffratio_training_one-step_diffusion_models_without_teacher_supervision/](https://en.papernotes.org/NeurIPS2026/image_generation/diffratio_training_one-step_diffusion_models_without_teacher_supervision/)  

## TL;DR
DiffRatio eliminates the dual-score estimation bias in traditional score-based distillation by directly estimating the score difference between student and data distributions via the gradient of a learned time-conditioned log density ratio, achieving SOTA teacher-free one-step generation on CIFAR-10 and ImageNet alongside test-time parallel importance resampling.

## Background & Motivation
Diffusion models have become the prevailing generative modeling paradigm across image, video, and 3D synthesis due to their impressive sample fidelity and stable training dynamics. However, generating high-quality samples from Gaussian denoising trajectories typically requires tens to thousands of sequential network evaluations (NFEs), which severely degrades sampling efficiency and hampers real-time interactive applications. While continuous-time differential equation solvers and adaptive covariance techniques can compress sampling down to 10–20 steps, pushing generation into the extreme 1-step regime without sacrificing perceptual quality requires distillation methods. Among them, score-based distillation—most notably Variational Score Distillation (VSD)—distills multi-step pretrained teachers into one-step latent variable models by matching probability scores.

Despite their empirical success, conventional score-based distillation pipelines suffer from compounded gradient estimation biases. In the standard two-stage paradigm, a teacher score network is first pretrained on real data, inevitably incurring score approximation errors due to capacity limits and optimization bottlenecks. During the subsequent distillation stage, the student generator relies entirely on this imperfect teacher for external guidance, while also having to maintain a separate student score network to track its own non-stationary distribution. The resulting distillation gradient depends on the difference between the student and teacher score predictions, causing estimation errors from both networks to accumulate. Critically, because the teacher supervision error is systemic and static, no amount of student network training can eradicate this bias, and concurrently evaluating three neural networks incurs prohibitive GPU memory and compute overhead.

To break this impasse, this paper introduces an alternative perspective: since the gradient of the diffusive divergence fundamentally depends on the score difference between the student and data distributions, and this score difference mathematically equals the gradient of the log density ratio, one does not need to estimate the two individual scores separately. **Core idea: recast diffusion distillation as time-conditioned density ratio estimation by training a single lightweight classifier to estimate the log density ratio directly, eliminating teacher supervision bias while enabling training-free parallel importance resampling during inference.**

## Method

### Overall Architecture
DiffRatio adopts a streamlined two-stage framework: first, a score network is pretrained on target data using standard denoising score matching (DSM) and fixed at an initial timestep $t=t_{\text{init}}$ to initialize the one-step generator; next, the framework completely dispenses with teacher score evaluation and trains a lightweight time-conditioned binary classifier $c_\eta(x_t, t)$. During each training iteration, the generator produces single-step samples $x_0 = g_\theta(z)$, which are perturbed to a randomly sampled diffusion noise level $t$; real data samples are perturbed with matching noise. The classifier learns to distinguish noisy real samples from noisy generated samples, producing posterior class probabilities that yield the exact log density ratio. Analytical gradients of this log-ratio with respect to input coordinates are backpropagated into the generator under diffusive divergence objectives. At inference time, the converged classifier is further repurposed as a built-in verifier to conduct parallel importance resampling across candidate samples, scaling generation fidelity without sequential overhead or external reward models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DSM Pretrained Score Weights<br/>Fix timestep t=t_init to initialize generator"] --> B["Time-Conditioned Forward Noising<br/>Perturb model q_θ(x_t) and target p_d(x_t)"]
    B --> C["Diffusive Density Ratio Estimator<br/>Lightweight classifier fits Bayes posterior"]
    C --> D["Analytical Log-Ratio Gradient<br/>Backpropagate DiKL / DiJS / DiRM objectives"]
    D --> E["Inference-Time Parallel Scaling<br/>Importance resampling over 1-step candidates"]
```

### Key Designs

**1. Diffusive Density Ratio Estimation: Eliminating Compounded Score Biases**

Conventional Variational Score Distillation (VSD) updates student generator parameters $\theta$ via the difference between a student score network $s_{\psi_2}^{q_\theta}(x_t, t)$ and a pretrained teacher score network $s_{\psi_1}^{p_d}(x_t, t)$:
$$\nabla_{\theta}\mathrm{DiKL} \approx \sum_{t=1}^T w(t) \int q_\theta(x_t) \left( s_{\psi_2}^{q_\theta}(x_t,t) - s_{\psi_1}^{p_d}(x_t,t) \right) \frac{\partial x_t}{\partial \theta} dx_t$$
Training these two score networks independently causes approximation errors to compound directly. DiffRatio exploits the identity $\nabla_{x_t}\log q_\theta(x_t) - \nabla_{x_t}\log p_d(x_t) = \nabla_{x_t}\log\frac{q_\theta(x_t)}{p_d(x_t)}$. By setting up a balanced binary classification task across noise levels $t$ (assigning $y=1$ for real data and $y=0$ for model samples), Bayes' rule dictates that the optimal classifier $c^*(x_t, t) = p(y=1|x_t)$ satisfies:
$$\nabla_{x_t}\log\frac{q_\theta(x_t)}{p_d(x_t)} = \nabla_{x_t} \operatorname{logit}(1 - c^*(x_t, t))$$
The gradient of DiKL is thus evaluated directly using the spatial derivative of the classifier's logit output. This formulation compresses the three-network distillation pipeline down to two networks, sidesteps the error accumulation of dual score estimators, and removes the persistent bias imposed by imperfect teacher supervision.

**2. Divergence Objective Generalization: From DiKL to DiJS and Realism Maximization**

With access to the density-ratio classifier $c_\eta$, the training objective is no longer confined to reverse KL divergence. Replacing the logit transform with a logarithm yields the Diffusive Jensen-Shannon (DiJS) divergence gradient estimator:
$$\nabla_\theta \mathrm{DiJS}(q_\theta(x_0) \| p_d(x_0)) \approx \sum_{t=1}^T w(t) \int q_\theta(x_t) \nabla_{x_t} \log (1 - c_\eta(x_t, t)) \frac{\partial x_t}{\partial \theta} dx_t$$
This objective explicitly minimizes the probability of generated samples being classified as fake across all noise levels. Furthermore, DiffRatio introduces the Diffusive Realism Maximization (DiRM) criterion, which maximizes the likelihood of generated samples being classified as real:
$$\nabla_\theta \mathrm{DiRM}(\theta) \approx - \sum_{t=1}^T w(t) \int q_\theta(x_t) \nabla_{x_t} \log c_\eta(x_t, t) \frac{\partial x_t}{\partial \theta} dx_t$$
Crucially, unlike classic GAN min-max optimization, DiffRatio does not suffer from adversarial training instability or discriminator mode collapse, achieving smooth convergence without requiring heuristic gradient penalties or spectral normalization.

**3. Lightweight U-Net Encoder Architecture and Feature-Rich Initialization**

To maximize computational efficiency, DiffRatio implements $c_\eta(x_t, t)$ using solely the encoder backbone of the teacher U-Net capped with a sigmoid activation, rather than an entire U-Net. This cuts auxiliary parameter counts and FLOPs roughly in half compared to a full score model. Moreover, when training one-step models in high-dimensional image spaces, random weight initialization causes severe mode collapse. Extensive empirical analysis reveals that this collapse is not caused by the lack of an initial functional mapping from latents to images, but rather stems from the absence of multi-level feature representations. Initializing the one-step generator with the weights of a diffusion model pretrained via multi-level DSM (fixing $t_{\text{init}}=2.5$) provides rich multi-scale features that permanently stabilize distillation.

**4. Inference-Time Parallel Scaling via Importance Resampling**

In prior distillation literature, auxiliary networks (such as student score models or discriminators) are discarded after training. DiffRatio recognizes that the trained density-ratio classifier at minimum noise level $t_{\text{min}}$ still captures subtle distribution discrepancies between $q_\theta(x_0)$ and $p_d(x_0)$. Since $p_d(x_0) = q_\theta(x_0) \frac{p_d(x_0)}{q_\theta(x_0)}$, the system draws $M$ candidate samples $x_0^{(1:M)} \sim q_\theta(x_0)$ in parallel and selects a final sample via categorical sampling:
$$w(x_0^{(i)}) \approx \frac{c_\eta(x_{t_{\text{min}}}^{(i)}, t_{\text{min}})}{1 - c_\eta(x_{t_{\text{min}}}^{(i)}, t_{\text{min}})}, \quad i \sim \mathrm{Cat}\left( \frac{w(x_0^{(1)})}{\sum_j w(x_0^{(j)})}, \dots, \frac{w(x_0^{(M)})}{\sum_j w(x_0^{(j)})} \right)$$
This enables a principled test-time compute scaling mechanism: increasing candidate pool size $M$ monotonically reduces sampling bias. Because candidate generation and ratio evaluations are completely independent across samples, this test-time refinement is executed with full parallelism on modern hardware, incurring zero sequential latency increase.

### Loss & Training
The framework executes an alternating single-step update scheme:
1. Diffusion time $t' \in [t_{\text{min}}, t_{\text{max}}]$ is sampled according to a power law distribution;
2. Single-step generator produces $x_0 = g_\theta(z)$, noised to $x_{t'}$, alongside real data samples noised to $x'_{t'}$;
3. Classifier $c_\eta$ is optimized with binary cross-entropy loss: $\mathcal{L}_{\text{BCE}} = - \mathbb{E}_{p_d}[\log c_\eta(x'_{t'}, t')] - \mathbb{E}_{q_\theta}[\log(1 - c_\eta(x_{t'}, t'))]$;
4. Freezing classifier weights, the analytical gradient $\nabla_{x_t}\log(1 - c_\eta)$ is backpropagated to update generator weights $\theta$ under the DiJS criterion with variance-exploding (VE) weighting $w(t) = \sigma_t^2$;
5. Training uses Adam with learning rate $5 \times 10^{-5}$ on CIFAR-10 (batch size 64) and $10^{-4}$ on ImageNet (batch size 4096), without any adversarial regularization tricks.

## Key Experimental Data

### Main Results
DiffRatio was evaluated across unconditional CIFAR-10 ($32\times 32$), class-conditional ImageNet $64\times 64$, and high-resolution ImageNet $512\times 512$, comparing against multi-step teachers, from-scratch 1-step models, and teacher-supervised distillation baselines.

| Dataset | Category | Method | Sampling Steps (NFE) | FID (↓) | Inception Score (↑) |
|---|---|---|---|---|---|
| CIFAR-10 (32×32) | Multi-step Teacher | EDM (Karras et al.) | 35 | 2.04 | 9.84 |
| CIFAR-10 (32×32) | From-scratch (No Teacher) | iCT-deep (Song & Dhariwal) | 1 | 2.51 | 9.76 |
| CIFAR-10 (32×32) | Teacher-Supervised Distillation | Progressive Distillation | 1 | 8.34 | 8.69 |
| CIFAR-10 (32×32) | Teacher-Supervised Distillation | Diff-Instruct (VSD) | 1 | 4.53 | - |
| CIFAR-10 (32×32) | Teacher-Supervised Distillation | SiD (Zhou et al.) | 1 | 2.03 | 10.02 |
| CIFAR-10 (32×32) | Teacher-Supervised Distillation | SiDA (Zhou et al.) | 1 | 1.52 | 10.32 |
| CIFAR-10 (32×32) | **Ours (Teacher-Free Distillation)** | **DiffRatio-DiRM** | 1 | 4.87 | 9.85 |
| CIFAR-10 (32×32) | **Ours (Teacher-Free Distillation)** | **DiffRatio-DiKL** | 1 | 3.81 | 9.90 |
| CIFAR-10 (32×32) | **Ours (Teacher-Free Distillation)** | **DiffRatio-DiJS** | 1 | **2.39** | **9.93** |
| ImageNet 64×64 | Multi-step Teacher | EDM (Karras et al.) | 79 | 2.44 | - |
| ImageNet 64×64 | Teacher-Supervised Distillation | Diff-Instruct | 1 | 5.57 | - |
| ImageNet 64×64 | Teacher-Supervised Distillation | SiD | 1 | 2.02 | - |
| ImageNet 64×64 | Teacher-Supervised Distillation | DMD2 (w/ GAN) | 1 | 1.51 | - |
| ImageNet 64×64 | **Ours (Teacher-Free Distillation)** | **DiffRatio-DiJS** | 1 | **1.54** | - |
| ImageNet 512×512 | Multi-step Teacher | EDM2-M (w/ CFG) | 126 | 2.01 | - |
| ImageNet 512×512 | Teacher-Supervised Distillation | SiD-M | 1 | 2.06 | - |
| ImageNet 512×512 | Teacher-Supervised Distillation | SiDA-M | 1 | 1.55 | - |
| ImageNet 512×512 | **Ours (Teacher-Free Distillation)** | **DiffRatio-DiJS-M** | 1 | **1.41** | - |

On high-resolution ImageNet $512\times 512$, DiffRatio-DiJS-M attains an FID of 1.41 with a single forward pass, substantially outperforming the 126-step EDM2-M teacher (FID 2.01) as well as leading teacher-supervised distillation baselines SiD-M (2.06) and SiDA-M (1.55).

### Ablation Studies & Analysis

**1. Gradient Bias and Score Difference Accuracy in 2D Toy Problem**

On a 40-component 2D Gaussian mixture with closed-form ground-truth score difference $\Delta s^* = \nabla \log q_\theta - \nabla \log p_d$:

| Method | Gradient Estimator Mechanism | Relative L2 Error (↓) | Cosine Sim (↑) | Log-MMD (↓) | Log-density (↑) |
|---|---|---|---|---|---|
| Ground Truth (True) | Analytical ground truth | - | 1.000 | - | -6.65 |
| Standard VSD | Two DSM score networks ($s^{q_\theta} - s^{p_d}$) | Substantially higher | Substantially lower | -5.25 | -10.88 |
| **DiffRatio (Ours)** | **Single classifier derivative ($\nabla \operatorname{logit}$)** | **Consistently lower** | **Near 1.0 across all $t$** | **-6.08** | **-6.79** |

**2. Weight Initialization and Mode Collapse Mechanism (CIFAR-10)**

Disentangling functional mapping from feature space richness under the DiJS training objective:

| Initialization Strategy | Pretraining Dataset & Classes | Resulting FID | Training Status |
|---|---|---|---|
| Random Initialization | - | Collapsed | Severe mode collapse |
| Single-level DSM Pretraining | Full CIFAR-10 (single fixed $t_{\text{init}}$) | Collapsed | Severe mode collapse |
| Multi-level DSM Pretraining | CIFAR-100 (10 non-overlapping classes) | Collapsed | Mode collapse |
| Multi-level DSM Pretraining | CIFAR-100 (50 non-overlapping classes) | 6.20 | Stable convergence |
| Multi-level DSM Pretraining | CIFAR-100 (90 non-overlapping classes) | 6.01 | Stable convergence |
| **Multi-level DSM Pretraining** | **Full CIFAR-10 (in-domain)** | **2.39** | **Best performance** |

**3. Inference-Time Parallel Scaling on ImageNet 512×512**

Importance resampling with learned ratio $w(x_0)$ at $t_{\text{min}}$ over $M$ parallel candidates:

| Candidate Pool Size $M$ | Sequential Latency Overhead | Cumulative Parallel NFEs | ImageNet 512×512 FID (↓) | Delta vs Baseline |
|---|---|---|---|---|
| 1 (Base 1-step) | 1 step | 1 | 1.41 | Baseline |
| 10 | 1 step | $10^\dagger$ | 1.35 | -0.06 |
| 20 | 1 step | $20^\dagger$ | 1.34 | -0.07 |
| 50 | 1 step | $50^\dagger$ | 1.34 | -0.07 |
| 100 | 1 step | $100^\dagger$ | **1.32** | **-0.09** |

### Key Findings
- **Compounded error elimination yields substantial gains**: In the 2D experiment, accumulating errors across two score networks degrades VSD's log-density to -10.88. DiffRatio's single-classifier estimator restores log-density to -6.79, closely matching the real data bound (-6.65).
- **DiJS achieves superior gradient stability**: DiffRatio-DiJS achieves 2.39 FID on CIFAR-10, outperforming DiKL (3.81) and DiRM (4.87), demonstrating the superiority of the symmetric Jensen-Shannon formulation.
- **Feature diversity, not functional mapping, prevents mode collapse**: Single-timestep pretraining matches the latent-to-image mapping of multi-step initialization but still collapses. In contrast, pretraining on 50+ unrelated CIFAR-100 classes prevents collapse, proving that multi-scale representation richness is what stabilizes one-step diffusion.
- **Zero-latency parallel scaling**: Scaling $M$ from 1 to 100 on ImageNet 512 monotonically improves FID from 1.41 to 1.32, demonstrating the effectiveness of the density-ratio network as an internal verifier.

## Strengths & Insights
- **Reformulating score differences as density ratio gradients**: Sidesteps the entrenched assumption that score distillation requires two separate score networks, leveraging Bayes' rule to convert the score gap into the spatial derivative of binary classification logits.
- **Non-adversarial stable training**: Avoids the brittle minimax dynamics and heuristic regularizers (gradient penalties, spectral normalization) typical of Diffusion-GANs, utilizing clean cross-entropy loss to guide one-step generators.
- **Dual-use auxiliary network for inference scaling**: Repurposes the distillation discriminator into a test-time verifier, enabling LLM-like compute scaling fully in parallel without sequential latency penalty.

## Limitations & Future Work
- **Requirement for initial diffusion pretraining weights**: Although the second-stage distillation dispenses with online teacher supervision, generator initialization still relies on multi-scale representations learned during pretraining, preventing cold-start training from pure random scratch.
- **Potential manifold density ratio saturation**: In high-dimensional spaces where generated and target distributions have limited overlap, the classifier logits at near-zero noise levels can saturate, narrowing effective gradient dynamics.
- **Future directions**: Investigating whether self-supervised latent autoencoder representations can substitute for full DSM pretraining; extending DiffRatio to text-to-image foundation models (SDXL, FLUX) and video diffusion pipelines.

## Related Work & Comparison
- **vs VSD / Diff-Instruct**: VSD and Diff-Instruct train two score networks simultaneously and suffer from error compounding. DiffRatio utilizes a single lightweight classifier to estimate the score difference directly, eliminating teacher bias while halving auxiliary network overhead.
- **vs SiD / SiDA**: SiDA relies on teacher weights, online teacher supervision, and student score estimation. DiffRatio completely discards online teacher score evaluations, outperforming SiDA in sample quality with a simpler pipeline.
- **vs Diffusion-GAN**: Diffusion-GAN relies on specialized StyleGAN generator architectures and sensitive adversarial tuning. DiffRatio is architecture-agnostic, running directly on standard EDM/EDM2 U-Nets without extra regularizers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical reduction of dual-score distillation into single-network density ratio estimation.
- Empirical Validation: ⭐⭐⭐⭐⭐ Thorough evaluation across 2D verification, CIFAR-10, ImageNet 512, feature space ablations, and inference-time scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, clear motivation, and strong narrative coherence.
- Practical Impact: ⭐⭐⭐⭐⭐ Establishes a teacher-free paradigm for one-step diffusion models with zero-latency parallel scaling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)
- [\[ICML 2025\] Revisiting Diffusion Models: From Generative Pre-training to One-Step Generation](../../ICML2025/image_generation/revisiting_diffusion_models_from_generative_pre-training_to_one-step_generation.md)
- [\[NeurIPS 2026\] FlashControl: One-Step Controllable Generator via Distillation-Friendly Single-Stream Teachers](https://en.papernotes.org/NeurIPS2026/image_generation/flashcontrol_one_step_controllable_generator_via_distillation_friendly_single_st/)
- [\[NeurIPS 2026\] Diff-Instruct with Diffused Reward: Towards Principled One-step Generator RL](https://en.papernotes.org/NeurIPS2026/image_generation/diff_instruct_with_diffused_reward_towards_principled_one_step_generator_rl/)
- [\[NeurIPS 2026\] Training Data Attribution in Diffusion Models via Mirrored Unlearning and Noise-Consistent Skew](https://en.papernotes.org/NeurIPS2026/image_generation/training_data_attribution_in_diffusion_models_via_mirrored_unlearning_and_noise-/)

</div>

<!-- RELATED:END -->
