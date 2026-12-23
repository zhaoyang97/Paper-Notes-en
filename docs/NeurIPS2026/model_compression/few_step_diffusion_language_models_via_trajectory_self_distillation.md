---
title: >-
  [Paper Note] Few-Step Diffusion Language Models via Trajectory Self-Distillation
description: >-
  [NeurIPS 2026][Model Compression][Diffusion Language Model] Trajectory self-distillation (T3D) matches full-step teacher reverse trajectories with Direct Discriminative Optimization and early-token path-consistency to eliminate factorization error under few-step parallel decoding.
tags:
  - NeurIPS 2026
  - Model Compression
  - Diffusion Language Model
  - Trajectory Distillation
  - Direct Discriminative Optimization
date: 2026-10-30
content_hash: 9a17e596ce5a7bab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/few_step_diffusion_language_models_via_trajectory_self_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/few_step_diffusion_language_models_via_trajectory_self_distillation/) for clean math rendering, diagrams, and cross-venue search.

# Few-Step Diffusion Language Models via Trajectory Self-Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12262](https://arxiv.org/abs/2602.12262)  
**Code**: [https://github.com/Tyrion58/T3D](https://github.com/Tyrion58/T3D)  
**Area**: Model Compression  
**Keywords**: diffusion language model, self-distillation, trajectory distillation, token factorization error, Direct Discriminative Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/few_step_diffusion_language_models_via_trajectory_self_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/few_step_diffusion_language_models_via_trajectory_self_distillation/)  

## TL;DR
To resolve the catastrophic degradation of masked diffusion language models under step compression caused by token factorization approximations, this paper introduces T3D, a trajectory self-distillation framework that matches the teacher's full denoising trajectory via reverse-KL Direct Discriminative Optimization (DDO) and early-token path-consistency regularization, closing the gap between few-step and full-step diffusion decoding.

## Background & Motivation
Diffusion large language models (DLLMs) hold significant promise for accelerated text generation via parallel decoding and non-autoregressive refinement. However, existing DLLMs require long decoding chains comprising dozens or hundreds of diffusion steps, severely capping their inference throughput. When the number of sampling steps is aggressively reduced to emit multiple tokens per step, generation quality degrades sharply, often leading to degenerate sentences or broken reasoning trajectories.

The fundamental culprit behind this breakdown is the mean-field parameterization inherent to masked diffusion language models (MDLMs). In reverse denoising, the joint distribution over missing tokens is factorized into independent per-token distributions for computational tractability. Under full-step sampling budgets, only a tiny fraction of tokens are unmasked at each step, allowing fine-grained iterative steps to capture cross-token dependencies. In contrast, under aggressive few-step decoding, large jumps force the model to predict many tokens simultaneously; ignoring inter-token correlations causes a dramatic spike in Conditional Total Correlation (Conditional TC) and factorization error. Prior attempts to accelerate diffusion via endpoint-only self-distillation (such as rectified flow-based ReDi) fail fundamentally in discrete MDLMs: because the fully masked initial prior is deterministic, endpoint supervision reduces the Conditional TC to an irreducible constant of the underlying data distribution, leaving intermediate factorization errors completely unaddressed.

To break this theoretical and empirical impasse, the supervision paradigm must shift from the static endpoint to the complete generative path. **Core idea: distill a few-step student by supervising on intermediate state pairs sampled along the teacher's full generative trajectory, leveraging Direct Discriminative Optimization (DDO) to induce mode-seeking reverse-KL behavior, and applying early-token path-consistency weighting to arrest cascading error propagation under tight step budgets.**

## Method

### Overall Architecture
The T3D pipeline consists of offline teacher rollout collection and student trajectory distillation. The teacher model executes full-step reverse denoising with static decoding and low-confidence remasking, recording token decoding steps and intermediate states $({\mathbf{x}}_0, {\mathbf{x}}_t)$. The student model, initialized from the teacher, is trained to predict clean states from intermediate teacher rollout states using a trajectory-level Direct Discriminative Optimization (DDO) objective alongside an early-token weighted path-consistency regularizer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Teacher Model<br/>Full-step reverse denoising rollouts"] --> B["Trajectory Collection & State Extraction<br/>Record decoding order & intermediate pairs"]
    B --> C["Trajectory Self-Distillation<br/>Intermediate transition matching reduces TC"]
    C --> D["Direct Discriminative Optimization DDO<br/>Implicit discriminator induces mode-seeking"]
    D --> E["Path-Consistency Regularization<br/>Early-decoded tokens weighted with linear decay"]
    E --> F["Few-Step Diffusion Student<br/>Fast parallel jump decoding"]
```

### Key Designs

**1. Trajectory Self-Distillation: Lowering Conditional Total Correlation Across Nontrivial Intervals**

Addressing the fundamental limitation of endpoint-only distillation (${\mathbf{x}}_T \to {\mathbf{x}}_0$) which fails to minimize factorization error under a deterministic mask prior $p({\mathbf{x}}_T) = \delta_{\mathbf{m}}$, T3D samples intermediate state pairs $({\mathbf{x}}_0, {\mathbf{x}}_t)$ directly from the teacher's generative trajectory. Because $p({\mathbf{x}}_0 \mid {\mathbf{x}}_T) = q({\mathbf{x}}_0)$ holds identically for any model under a deterministic prior, endpoint-only Conditional TC $TC_J({\mathbf{x}}_0 \mid {\mathbf{x}}_T) = \mathrm{KL}(q({\mathbf{x}}_0) \,\|\, \prod_{i=1}^L q({\mathbf{x}}_0^i))$ is an immutable constant. In contrast, by supervising on intermediate intervals $s < t$, trajectory self-distillation exploits the Pythagorean inequality for KL divergence to guarantee:

$$\mathbb{E}_t \left[ TC_{J_{\theta^*}}({\mathbf{x}}_s \mid {\mathbf{x}}_t) \right] \leq \mathbb{E}_t \left[ TC_{J_{\phi}}({\mathbf{x}}_s \mid {\mathbf{x}}_t) \right]$$

Aligning the student's transitions with intermediate teacher states demonstrably suppresses Conditional TC across aggressive jumps, enabling the student to skip intermediate steps without collapsing the predictive distribution.

**2. Direct Discriminative Optimization (DDO) for Mode-Seeking Trajectory Alignment**

Standard forward-KL trajectory objectives exhibit a mode-covering tendency, causing over-smoothed probability distributions that harm precision on structured reasoning tasks. T3D integrates Direct Discriminative Optimization (DDO), which parameterizes an implicit discriminator via likelihood ratios against a frozen reference model $p_{\theta_{\text{ref}}}$ without adding discriminator parameters. The per-step objective is formulated as:

$$l(\theta) = -\log \sigma\left( \mathbb{E}_{{\mathbf{x}}_0 \sim p_{\phi}^{\text{Tra}}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}\left[\log \frac{p_{\theta}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}{p_{\theta_{\text{ref}}}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}\right] \right) - \log\left(1 - \sigma\left( \mathbb{E}_{{\mathbf{x}}_0 \sim p_{\theta_{\text{ref}}}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}\left[\log \frac{p_{\theta}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}{p_{\theta_{\text{ref}}}({\mathbf{x}}_0 \mid {\mathbf{x}}_t)}\right] \right)\right)$$

The first term encourages the student to assign higher likelihood to teacher trajectory samples than the reference model, while the second term penalizes overestimation of reference rollouts. This induces an ideal exploration-exploitation dynamic: high entropy is maintained at the fully masked stage for broad hypothesis exploration, followed by a sharp drop in entropy during subsequent steps to concentrate mass on the teacher's high-probability modes.

**3. Early-Token Weighted Path-Consistency Regularization**

In few-step non-autoregressive decoding, tokens unmasked early in the sequence serve as conditional anchors for subsequent unmasking passes. Consequently, early decoding mistakes propagate cascading errors across the entire remaining sequence. T3D introduces a temporal-decay weighting: if token ${\mathbf{x}}_0^i$ is decoded at step $\pi_i \in [B]$ under a budget of $B$ steps, its weight is defined as $w_i = \frac{B - \pi_i + 1}{B}$:

$$\mathcal{L}_{\text{path}}(\theta) = -\mathbb{E}_{p_{\phi}({\mathbf{x}}_t)} \mathbb{E}_{{\mathbf{x}}_0 \sim p_{\phi}(\cdot \mid {\mathbf{x}}_t)}\left[\sum_{i=1}^L w_i \log p_{\theta}({\mathbf{x}}_0^i \mid {\mathbf{x}}_t^{(i)})\right]$$

Compared to uniform weighting or late-token emphasis, this schedule assigns maximum gradient pressure to the earliest frontier decisions, stabilizing the foundation of the generation chain.

### Loss & Training
The overall training loss combines the trajectory DDO objective and the path-consistency regularizer:

$$\mathcal{L}_{\text{T3D}}(\theta) = \mathcal{L}_{\text{traj-DDO}}(\theta) + \lambda \mathcal{L}_{\text{path}}(\theta)$$

where the regularization weight $\lambda = 0.2$ was selected via ablation studies. The student is initialized from the pretrained teacher, while the reference model $p_{\theta_{\text{ref}}}$ is updated every 10 global steps with the student's current weights via stop-gradient. Furthermore, to guard against overfitting to specific trajectory artifacts, input mask tokens are replaced with uniformly sampled vocabulary tokens with probability $p_{\text{rand}}$, enhancing general denoising robustness.

## Key Experimental Results

### Main Results
Evaluations were conducted on both block-diffusion (SDAR-1.7B-Chat, SDAR-4B-Chat) and full-diffusion (LLaDA-8B-Instruct) models across reasoning and coding benchmarks. The table below presents accuracy on SDAR-4B-Chat with block size 8 under different tokens-per-step (TokPS) budgets:

| Model Config / TokPS | Method | MATH500 | GSM8K | MBPP | HumanEval | AVG. Acc | Rel. Gain |
|---|---|---|---|---|---|---|---|
| TokPS = 2 (BS=8) | Original Model | 49.60 | 72.33 | 33.40 | 46.95 | 50.57 | - |
| TokPS = 2 (BS=8) | SFT | 54.44 | 77.41 | 25.60 | 29.88 | 46.83 | -7.40% |
| TokPS = 2 (BS=8) | ReDi | 23.60 | 71.87 | 19.20 | 23.17 | 34.46 | -31.86% |
| TokPS = 2 (BS=8) | dParallel | 51.20 | 75.97 | 18.20 | 28.66 | 43.51 | -13.96% |
| TokPS = 2 (BS=8) | **T3D (Ours)** | **61.60** | **81.96** | **37.00** | **56.10** | **59.17** | **+17.01%** |
| TokPS = 4 (BS=8) | Original Model | 16.80 | 41.02 | 10.00 | 16.46 | 21.07 | - |
| TokPS = 4 (BS=8) | SFT | 40.20 | 55.42 | 8.80 | 11.59 | 29.00 | +37.64% |
| TokPS = 4 (BS=8) | ReDi | 20.20 | 47.84 | 6.80 | 6.71 | 20.39 | -3.23% |
| TokPS = 4 (BS=8) | dParallel | 40.80 | 53.83 | 9.60 | 20.12 | 31.09 | +47.56% |
| TokPS = 4 (BS=8) | **T3D (Ours)** | **44.80** | **63.99** | **21.20** | **23.17** | **38.29** | **+81.73%** |

On LLaDA-8B-Instruct under aggressive step compression (TokPS = 8), T3D achieved 25.20% on MATH500 and 70.13% on GSM8K, attaining a 47.13% average accuracy—a **+175.47%** relative gain over the original model (17.11%) and substantially outperforming CDLM (27.43%) and dParallel (36.58%).

### Ablation Study
Component-wise ablation on SDAR-4B-Chat under TokPS = 4 and block size 8 (averaged across four benchmarks):

| Config | Mechanism | Average Acc (%) | Rel. Gain vs Original |
|---|---|---|---|
| Original Model | Untuned baseline under aggressive compression | 16.80 | - |
| (a) + Trajectory Distillation (TD) | Forward-KL matching intermediate $({\mathbf{x}}_0, {\mathbf{x}}_t)$ pairs | 38.80 | +130.95% |
| (b) + Direct Discriminative Optimization (DDO) | Mode-seeking trajectory matching | 43.20 | +157.14% |
| (c) + Path Loss (Full T3D) | Early-token linear decay weighting | **45.00** | **+167.86%** |

### Key Findings
- **Trajectory supervision drives primary gains**: Transitioning from the original model (16.80%) to trajectory distillation (38.80%) provides an immediate +22.00% absolute gain, confirming that supervising intermediate reverse states is essential to suppressing factorization error during large decoding jumps.
- **Zero forgetting of full-step diffusion capability**: When few-step distilled models are evaluated under traditional full-step decoding (1 token per step), dParallel collapses catastrophically (0.40% on MATH500), whereas T3D maintains 70.00% accuracy on SDAR-4B-Chat, matching or exceeding the original pretrained teacher (68.00%).
- **Seamless synergy with dynamic adaptive decoding**: Under dynamic decoding (confidence threshold 0.9), T3D increases GSM8K accuracy by +10.8% while achieving $1.45\times$ higher throughput than the original model, unmasking more tokens per step due to sharper, more confident predictive modes.

## Highlights & Insights
- **Theoretical demystification of discrete diffusion distillation**: The paper proves why rectified-flow-style endpoint distillation fails for discrete MDLMs due to the deterministic mask prior, resolving an open puzzle in the literature and establishing intermediate trajectory matching as the correct formulation.
- **Reverse-KL mode-seeking for discrete generation**: By framing trajectory alignment as an implicit GAN discriminator with DDO, the method achieves reverse-KL mode-seeking without auxiliary networks, mitigating over-smoothing and sharply boosting multi-step reasoning accuracy.
- **Temporal sensitivity in non-autoregressive decoding**: Identifying the asymmetric vulnerability of early tokens to cascading errors and introducing a decaying path-consistency loss offers an elegant, lightweight recipe for stabilizing fast decoding chains.

## Limitations & Future Work
- **Teacher performance bound and rollout cost**: Student capabilities remain strictly capped by the teacher's generative envelope, and generating full-step offline rollout trajectories requires non-trivial compute and storage overhead.
- **Narrow focus on structured tasks**: Empirical validation concentrates primarily on formal math and code reasoning benchmarks; additional evaluation is needed to confirm the preservation of nuance in open-ended creative text generation.
- **Future directions**: Integrating multi-step trajectory mixtures and exploring online reinforcement learning on top of distilled models could help break past the teacher's static capability ceiling.

## Related Work & Insights
- **vs ReDi**: ReDi applies rectified flow principles to discrete diffusion using only $({\mathbf{x}}_T, {\mathbf{x}}_0)$ pairs; T3D demonstrates that this cannot reduce Conditional TC under a mask prior, whereas intermediate trajectory matching successfully resolves few-step degradation.
- **vs dParallel**: dParallel maximizes transition likelihood from pure noise to clean outputs, but destroys the fine-grained intermediate denoising manifold (evidenced by its collapse to 0.4% under full-step decoding); T3D completely preserves full-step fidelity.
- **vs Continuous Consistency Models**: Unlike consistency models designed for continuous Euclidean spaces and Gaussian transitions, T3D tackles the unique token factorization error of discrete mask-state transitions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous theoretical explanation for discrete diffusion distillation failures and resolves it via trajectory matching and DDO.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates both block and full diffusion models across diverse benchmarks, including full-step retention, dynamic decoding, and multi-seed tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition linking the theoretical bottleneck of Conditional TC to concrete algorithmic components.
- Value: ⭐⭐⭐⭐⭐ Accelerates diffusion language models toward real-time deployment without sacrificing reasoning capabilities or full-step utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Continuous-Time Distribution Matching for Few-Step Diffusion Distillation](continuous_time_distribution_matching_for_few_step_diffusion_distillation.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models](procedural_memory_distillation_online_reflection_for_self-improving_language_mod.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] GeoSprint: Geometric Redundancy-Aware Step Pruning for Inference in Diffusion Transformers](https://en.papernotes.org/NeurIPS2026/model_compression/geosprint_geometric_redundancy_aware_step_pruning_for_inference_in_diffusion_tra/)

</div>

<!-- RELATED:END -->
