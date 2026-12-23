---
title: >-
  [Paper Note] diffusion fine-tuning with rewarded moment matching distillation
description: >-
  [NeurIPS 2026][Model Compression][diffusion distillation] The paper introduces Rewarded Moment Matching Distillation (RMMD), a two-stage post-training framework that repurposes intermediate moment-matching distillation loss as an on-policy integral regularizer with single-step gradient backpropagation, achieving a 7.5× inference speedup on the GenCast weather model while outperforming the teacher across 93% of physical variables.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "diffusion distillation"
  - "reward fine-tuning"
  - "moment matching distillation"
  - "on-policy alignment"
  - "weather forecasting acceleration"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/diffusion_fine_tuning_with_rewarded_moment_matching_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/diffusion_fine_tuning_with_rewarded_moment_matching_distillation/) for clean math rendering, diagrams, and cross-venue search.

# diffusion fine-tuning with rewarded moment matching distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.30414](https://arxiv.org/abs/2606.30414)  
**Code**: [https://github.com/google-deepmind/graphcast](https://github.com/google-deepmind/graphcast)  
**Area**: Model Compression  
**Keywords**: diffusion distillation, reward fine-tuning, moment matching distillation, on-policy alignment, weather forecasting acceleration  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/diffusion_fine_tuning_with_rewarded_moment_matching_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/diffusion_fine_tuning_with_rewarded_moment_matching_distillation/)  

## TL;DR
The paper introduces Rewarded Moment Matching Distillation (RMMD), a two-stage post-training framework that repurposes intermediate moment-matching distillation loss as an on-policy integral regularizer with single-step gradient backpropagation, achieving a 7.5× inference speedup on the GenCast weather model while outperforming the teacher across 93% of physical variables.

## Background & Motivation
Diffusion models have become the standard foundation for generative modeling across high-resolution image synthesis and complex physical dynamical systems, largely due to their stable regression objectives over noise-corrupted trajectories. However, inference requires sequentially evaluating a learned score or denoising network over dozens to hundreds of steps, which imposes severe latency and computational bottlenecks. To address these deployment constraints, research in diffusion post-training has developed along two largely isolated tracks: few-step distillation (such as consistency models and moment-matching distillation) to compress sampling iterations, and reward fine-tuning (via reinforcement learning or differentiable objectives) to steer generative outputs toward task-specific preferences and physical targets.

Integrating distillation and reward fine-tuning reveals fundamental trade-offs. Jointly training distillation and reward maximization in a single phase—as done in single-step approaches like DI++—causes reward signals to rapidly steer samples outside the teacher's input distribution, destabilizing the distillation objective. Conversely, fine-tuning an already distilled multi-step generator requires differentiating through iterative denoising steps; unrolling the full multi-step computation graph incurs prohibitive memory costs, whereas truncating backpropagation (such as DRaFT-1 differentiating only through the final step or ReFL evaluating noisy intermediate states) introduces substantial gradient bias or high-frequency adversarial artifacts. Noise-perturbation methods such as HyperNoise bypass chain differentiation but remain structurally constrained to low-frequency modifications. Crucially, existing multi-step distilled generators lack a principled regularizer that prevents reward hacking while preserving the original distributional fidelity across intermediate time steps.

This paper tackles the challenge from a distributional perspective: multi-step Moment Matching Distillation (MMD) natively captures intermediate denoising marginals; by transitioning the fine-tuning step to an on-policy regime and reusing the frozen moment-matching loss as an integral divergence regularizer, one can backpropagate through single-step predictions on re-noised on-policy samples without multi-step unrolling. **Core idea: A two-stage RMMD framework that first establishes a high-fidelity reference via 8-step MMD and subsequently fine-tunes the student using single-step reward gradients on re-noised on-policy rollouts, regularized by the repurposed moment-matching loss to achieve extreme inference speedups alongside robust reward alignment.**

## Method

### Overall Architecture
RMMD operates in two systematic stages. In the first stage (unsupervised distillation), a base diffusion model is distilled into a multi-step student (e.g., 8-step or 2-step sampling) using standard Moment Matching Distillation (MMD) to align intermediate denoising marginals with the teacher; once trained, this student $\Phi_{\theta_0}$ and its auxiliary moment network $m_{\text{student}}$ are frozen as a distributional anchor. In the second stage (on-policy reward fine-tuning), the student generates full trajectories from its current policy to obtain clean samples, which are then re-noised to random intermediate timesteps. The model takes a single denoising step to predict clean states, evaluating differentiable reward gradients alongside the on-policy MMD loss and an L2 reference regularizer, capturing high-fidelity updates without unrolling multi-step backpropagation graphs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Noise x1 and Conditioning"] --> B["Stage 1: Frozen Baseline Distillation<br/>8-step MMD pre-training establishes reference network"]
    B --> C["Stage 2: On-Policy Trajectory Sampling<br/>Student rolls out full K-step generation to produce samples"]
    C --> D["Single-Step Re-noising and Denoising Prediction<br/>Corrupt sample to timestep t and compute single-step x0"]
    D --> E["On-Policy Moment Matching Regularization<br/>Align predicted conditional moments with reference network"]
    D --> F["Single-Step Differentiable Reward Backpropagation<br/>Compute task reward gradient combined with L2 anchor loss"]
    E --> G["Gradient Aggregation and Parameter Update<br/>Jointly minimize RMMD objective to update student parameters"]
    F --> G
```

### Key Designs

**1. On-Policy Trajectory Re-noising with Single-Step Reward Backpropagation: Eliminating Offline Dataset Bottlenecks and Multi-Step Memory Overhead**

Naively injecting a reward gradient into the MMD loss relies on re-noising offline data samples from the fixed empirical distribution $p_t$. This bounds performance by the best reward present in the static dataset and causes distributional drift as the student evolves. RMMD remedies this by generating on-policy rollouts: at each iteration, the student network samples an entire trajectory using its current parameters $\theta$ over $K_{\text{student}}$ steps to yield clean samples $\tilde{x}_0 \sim p_\theta$. A stop-gradient operator is placed on $\tilde{x}_0$, and forward diffusion corruption is applied at a uniformly sampled timestep $t \in (0, 1]$:
$$x^{\text{pol}}_t = \alpha_t \text{sg}[\tilde{x}_0] + \sigma_t \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I_d)$$
The student network evaluates a single denoising forward pass $\hat{x}_0 = \Phi_\theta(x^{\text{pol}}_t, t, \xi)$, on which the differentiable reward $R(\hat{x}_0)$ is computed. The resulting gradient, $\nabla_\theta \mathcal{L}_{\text{Reward}}(\theta) = \mathbb{E}_{\hat{x}_0}[(\frac{\partial \hat{x}_0}{\partial \theta})^\top \nabla_{\hat{x}_0}R(\hat{x}_0)]$, requires backpropagating through only a single network evaluation rather than the entire sampling chain, drastically reducing peak GPU/TPU memory while ensuring that fine-tuning aligns with the true operational distribution of the student.

**2. On-Policy MMD Divergence Regularization: Distributional Anchor Against Reward Hacking**

Unconstrained reward maximization over multi-step distilled models often leads to severe reward hacking, where networks exploit blind spots of surrogate reward functions (such as high-frequency textures in vision models) at the expense of generation coherence. RMMD introduces the on-policy MMD loss as a principled regularizer. Conditioned on $x^{\text{pol}}_t$ and $\text{sg}[\hat{x}_0]$, an intermediate noisy state $x'_s \sim p_{\text{cond}}(x'_s | x^{\text{pol}}_t, \text{sg}[\hat{x}_0])$ is sampled at $s \in [t - \delta_{\text{student}}, t)$, evaluating the moment discrepancy between the active auxiliary network and the frozen reference network:
$$\nabla_\theta \mathcal{L}_{\text{MMD}}(\theta) = \mathbb{E}_{t,s,x^{\text{pol}}_t,\hat{x}_0,x'_s}\left[\left(\frac{\partial \hat{x}_0}{\partial \theta}\right)^\top \big(m_{\text{student}}(s,x'_s) - m_{\text{teacher}}(s,x'_s)\big)\right]$$
During fine-tuning, $m_{\text{teacher}}$ is replaced by the frozen auxiliary moment model learned during the initial MMD stage. This objective strictly penalizes deviations in intermediate denoising marginals, acting as an empirical proxy for an integral divergence penalty across trajectories and preserving generative naturalness while optimizing downstream rewards.

**3. Multi-Sample Scoring Rule Generalization: Continuous Ranked Probability Score Optimization for Weather Calibration**

In scientific forecasting tasks such as medium-range global weather modeling, diffusion models serve as generative probabilistic forecasters where capturing ensemble dispersion is critical. Standard distillation frequently suffers from under-dispersion, where ensemble spread collapses. RMMD generalizes its on-policy formulation to multi-sample scoring rules by optimizing the Continuous Ranked Probability Score (CRPS) as a multi-sample reward:
$$\text{CRPS}_r(\{\hat{x}^{\tau,i}\}_{i=1}^M, x^\tau) = \frac{1}{M}\sum_{i=1}^M |\hat{x}^{\tau,i}_{(r)} - x^\tau_{(r)}| - \frac{1}{2M(M-1)}\sum_{i=1}^M\sum_{j=1}^M |\hat{x}^{\tau,i}_{(r)} - \hat{x}^{\tau,j}_{(r)}|$$
The first term minimizes the absolute error of each ensemble member relative to the ground-truth verification state $x^\tau$, while the second term rewards ensemble variance to prevent under-dispersion. By generating $M=2$ on-policy members per batch and backpropagating both the negative CRPS gradient and the corresponding MMD regularization terms, RMMD guides the distilled generator to calibrate physical variance alongside trajectory accuracy.

### Loss & Training
The overall training objective during the RMMD fine-tuning phase is formulated as:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{MMD}}^{\text{online}}(\theta) - \lambda R(\hat{x}_0) + \lambda_{\text{reg}}\mathcal{L}_{\text{L2}}(\theta)$$
where $\mathcal{L}_{\text{L2}}(\theta) = \mathbb{E}_{t,x^{\text{pol}}_t,\xi}[\|\Phi_\theta(x^{\text{pol}}_t,t,\xi) - \Phi_{\theta_0}(x^{\text{pol}}_t,t)\|^2]$ penalizes structural shifts from the unperturbed initial student $\Phi_{\theta_0}$. For vision benchmarks, the authors fix $\lambda_{\text{reg}} = \lambda / 2$ and sweep the reward multiplier $\lambda$; for GenCast distillation, hyperparameters are set to $\lambda = 0.3$ and $\lambda_{\text{reg}} = 1.0$. Optimization uses the Adam optimizer with a cosine learning rate decay to zero, incurring only a 2× training compute overhead relative to offline distillation while securing on-policy stability.

## Key Experimental Results

### Main Results
RMMD is evaluated on class-conditional ImageNet generation (using U-ViT backbones) and global weather forecasting on ERA5 datasets (distilling the GenCast model with state dimensionality $d = 5,313,600$). For weather forecasting, performance is quantified via Relative CRPS Improvement over the 59-step GenCast teacher (averaged across all physical variables and lead times up to 7.5 days) and the Win Rate (fraction of variables and horizons where the distilled model outperforms the teacher).

| Model / Configuration | Inference Steps (NFE) | Speedup | Rel. CRPS Improv. (↑) | Win Rate (↑) |
|---|---|---|---|---|
| GenCast Teacher (Price et al., 2023) | 59 | 1.0× | 0.00% (Baseline) | N/A |
| Plain MMD Distillation | 8 | 7.5× | -1.32% | 4.9% |
| Optimized MMD (η=0.5, ρ=100) | 8 | 7.5× | +0.82% | 75.0% |
| RMMD w/ CRPS (Offline Sampling) | 8 | 7.5× | +1.11% | 89.2% |
| **RMMD w/ CRPS (On-Policy, Ours)** | **8** | **7.5×** | **+1.51%** | **93.0%** |

On ImageNet 64×64 and 512×512, the 8-step MMD starting point achieves FID scores closely matching the teacher (1.26 vs. 1.19 on ImageNet-64, substantially superior to the best 1-step DI++ baseline at 2.65). Across diverse reward functions (Black & White, Laplacian smoothness, Inception Score, CLIP alignment), RMMD establishes superior Pareto frontiers compared to DRaFT-1, DRaFT-2, and HyperNoise, avoiding both high-frequency adversarial artifacts and low-frequency saturation.

### Ablation Study
The authors thoroughly ablate sampling stochasticity, distillation schedules, and network dropout.

Table 1: Hyperparameter and Stochastic Churn Ablation on GenCast Distillation

| Configuration | Sampling Setup | Rel. CRPS Improv. | Win Rate | Note |
|---|---|---|---|---|
| Plain MMD | Default DDPM (η=1.0, ρ=7) | -1.32% | 4.9% | Default MMD hyper-parameters underperform on physical fields |
| MMD w/ η=0.5 | Reduced stochasticity (η=0.5) | +0.22% | 50.7% | Reducing sampling variance substantially boosts forecast fidelity |
| MMD (best) | Log-SNR uniform schedule (ρ=100) | +0.82% | 75.0% | Optimized schedule alleviates multi-scale atmospheric errors |
| MMD w/ Churn | Added EDM churn (S_noise=1.05) | +0.11% | 50.2% | Stochastic churn degrades distilled performance |
| GenCast Teacher w/o Churn | Removed teacher churn | -0.57% | 14.2% | Confirms that teacher relies on churn to mitigate under-dispersion |

Table 2: Ablation of Network Dropout and Schedule Shifting on ImageNet Distillation (FID, lower is better)

| Setting | I64 (8 steps) | I64 (2 steps) | I512 (2 steps) |
|---|---|---|---|
| MMD Reference (Salimans et al., 2024) | 1.24 | 3.86 | - |
| MMD Base Implementation | 1.35 | 2.00 | 9.70 |
| MMD + Dropout (0.1) | 1.37 | 1.66 | 5.40 |
| MMD + Dropout + Shifted Schedule ($b=\log 2$) | 1.26 | 1.40 | - |

### Key Findings
- **Superiority of On-Policy Sampling**: On-policy RMMD yields an additional +0.40% CRPS improvement and increases the win rate from 89.2% to 93.0% over offline sampling, confirming that optimizing against noisy versions of the generator's own rollouts suppresses error accumulation in autoregressive forecasting.
- **Autoregressive Extrapolation from Single-Step Objectives**: Although CRPS is optimized exclusively over a single 12-hour transition step, the distilled model's relative advantage over the teacher expands monotonically across multi-day autoregressive rollouts up to 7.5 days, verifying genuine distributional learning rather than myopic transition overfitting.
- **Resolution of Under-Dispersion via CRPS**: Analysis of the Spread-Skill Ratio reveals that while plain MMD causes severe under-dispersion at short lead times, RMMD's explicit multi-sample CRPS objective restores ensemble spread to match or exceed the uncompressed teacher without requiring heuristic churn.

## Highlights & Insights
- **Repurposing Distillation Loss as an On-Policy Divergence Penalty**: Instead of relying on auxiliary, poorly calibrated KL penalties, RMMD demonstrates that the moment-matching distillation objective naturally penalizes intermediate trajectory drift, offering a robust defense against reward hacking.
- **Scaling Diffusion Distillation to High-Dimensional Scientific Modeling**: By applying RMMD to GenCast's 5.3-million-dimensional state representations, the work validates that multi-sample scoring rule fine-tuning transfers seamlessly from vision benchmarks to real-world planetary dynamical systems.

## Limitations & Future Work
- **Performance Ceiling Bound by Stage-1 Distillation**: RMMD's fine-tuning phase is designed to steer sample distributions toward high rewards while preserving initial quality, but it does not intrinsically improve base FID scores beyond the initial MMD model.
- **Strict Requirement for Differentiable Reward Signals**: Backpropagating through $\nabla_{\hat{x}_0} R(\hat{x}_0)$ requires differentiable reward formulations, precluding direct deployment on black-box or non-differentiable simulators without differentiable surrogate networks.

## Related Work & Insights
- **vs. DI++ (Luo, 2024)**: DI++ restricts optimization to 1-step student models, incurring severe fidelity loss; RMMD leverages 8-step MMD to dominate the entire FID-Reward Pareto frontier.
- **vs. DRaFT (Clark et al., 2024)**: DRaFT backpropagates through multi-step sampling chains on undistilled models, suffering from heavy memory footprints and localized high-frequency artifacts; RMMD computes single-step gradients on re-noised on-policy states with MMD regularization.
- **vs. HyperNoise (Eyring et al., 2025)**: HyperNoise optimizes input noise perturbations and is structurally limited to low-frequency modifications; RMMD backpropagates through the entire network, successfully steering fine-grained semantic and physical structures.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Elegant reformulation of moment matching as an on-policy divergence regularizer]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive verification spanning ImageNet multi-resolution vision and global ERA5 weather dynamics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Precise mathematical formulation with clear architectural exposition]
- Value: ⭐⭐⭐⭐⭐ [Solves the fundamental trade-off between distillation speed and alignment fidelity in diffusion models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Continuous-Time Distribution Matching for Few-Step Diffusion Distillation](continuous_time_distribution_matching_for_few_step_diffusion_distillation.md)
- [\[NeurIPS 2026\] Distribution Matching Distillation without Fake Score Network](distribution_matching_distillation_without_fake_score_network.md)
- [\[ECCV 2026\] Cross-Resolution Distribution Matching for Diffusion Distillation](https://en.papernotes.org/ECCV2026/model_compression/cross-resolution_distribution_matching_for_diffusion_distillation/)
- [\[NeurIPS 2026\] ToPA: Block-wise Toeplitz Adaptation for Expressive and Efficient Fine-Tuning](https://en.papernotes.org/NeurIPS2026/model_compression/topa_block-wise_toeplitz_adaptation_for_expressive_and_efficient_fine-tuning/)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)

</div>

<!-- RELATED:END -->
