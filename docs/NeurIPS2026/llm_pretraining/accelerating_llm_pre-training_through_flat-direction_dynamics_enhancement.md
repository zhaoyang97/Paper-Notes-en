---
date: 2026-10-29
content_hash: 0aaea2e7b551cd80
description: '[NeurIPS 2026][LLM Pretraining][LLM pre-training] Based on a Riemannian
  Inertial System with Hessian Damping (RISHD), this paper introduces LITE, a generalized
  acceleration strategy that selectively amplifies learning rates and Hessian damping
  coefficients along flat directions via stateless fast subspace filtering, significantly
  speeding up Muon and SOAP in LLM pre-training.'
tags:
- NeurIPS 2026
- LLM Pretraining
- LLM pre-training
- Adaptive optimizers
- Riemannian ODE dynamics
- Flat-direction enhancement
- Hessian damping
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement/) for clean math rendering, diagrams, and cross-venue search.

# Accelerating LLM Pre-Training through Flat-Direction Dynamics Enhancement

**Conference**: NeurIPS 2026  
**arXiv**: [2602.22681](https://arxiv.org/abs/2602.22681)  
**OpenReview**: [https://openreview.net/forum?id=lKebtNgu8P](https://openreview.net/forum?id=lKebtNgu8P)  
**Code**: [https://github.com/SHUCHENZHU/LITE](https://github.com/SHUCHENZHU/LITE)  
**Area**: LLM Pretraining  
**Keywords**: LLM pre-training, Adaptive optimizers, Riemannian ODE dynamics, Flat-direction enhancement, Hessian damping  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement/)  

## TL;DR
Based on a Riemannian Inertial System with Hessian Damping (RISHD), this paper introduces LITE, a generalized acceleration strategy that selectively amplifies learning rates and Hessian damping coefficients along flat directions via stateless fast subspace filtering, significantly speeding up Muon and SOAP in LLM pre-training.

## Background & Motivation
Pre-training Large Language Models (LLMs) demands staggering computational budgets, making optimizer efficiency a defining determinant of modern AI scalability. The current industry workhorse, AdamW, relies on coordinate-wise diagonal scaling, which ignores non-diagonal parameter correlations within the Hessian and struggles to navigate ill-conditioned landscapes. Recently, advanced matrix-based optimizers such as Muon and SOAP have emerged, leveraging Kronecker-factored Fisher approximations to capture higher-order curvature information and demonstrating compelling convergence advantages in production-scale pre-training.

Despite these breakthroughs, existing matrix optimizers suffer from two fundamental bottlenecks. First, preconditioner-induced parameter updates remain largely isotropic across Hessian eigen-directions, resulting in updates that are overly conservative along flat trajectories—which govern total loss reduction—yet potentially aggressive along sharp, oscillatory directions. Second, conventional momentum schemes rely on simple linear Exponential Moving Average (EMA) formulations that impose isotropic damping, failing to exploit curvature structure in non-convex settings; even Nesterov-type momentum inherits rigid parameterizations rooted in convex optimization. The core tension lies in the lack of a unified theoretical framework that models how preconditioning and momentum synergistically shape optimization dynamics in non-convex, anisotropic landscapes, leaving practitioners unable to decouple and selectively boost slow-progressing trajectories.

To bridge this gap, the authors formulate adaptive optimization through continuous-time inertial dynamics on a Riemannian manifold, revealing that the preconditioner defines a local metric to ease ill-conditioning while momentum acts as a Riemannian damping force to suppress oscillations. **The core idea is to propose LITE, a principled acceleration framework that preserves stability along sharp directions while dynamically isolating and boosting both Hessian damping and learning rates along flat directions to expedite pre-training convergence.**

## Method

### Overall Architecture
LITE (Accelerating Adaptive Optimizers in LLM Pre-training) is designed around the "time-scale separation" inherent to deep learning loss landscapes: dynamics along sharp directions exhibit rapid, high-frequency oscillations that dictate stability but yield minimal loss reduction, whereas dynamics along flat directions evolve steadily and dictate terminal convergence. The overarching pipeline isolates the flat subspace in each parameter block without introducing additional optimizer states, and applies amplified step sizes alongside larger Hessian damping coefficients exclusively within this subspace.

The overall workflow proceeds through three stages: first, accumulating momentum and establishing the Riemannian metric structure from stochastic gradients; second, executing stateless, lightweight subspace filtering via composite Newton-Schulz or smooth eigenspace projection to partition sharp and flat subspaces; third, synthesizing parameter updates with decoupled damping and learning rate scaling before stepping forward.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Stochastic gradient G_k & momentum M_k-1"] --> B["Stage 1: RISHD Formulation<br/>Decouple momentum in cotangent space and preconditioning in tangent space"]
    B --> C["Stage 2: Stateless Subspace Filtering<br/>Composite Newton-Schulz or smooth thresholding for sharp/flat separation"]
    C --> D["Stage 3: Flat-Direction Dynamics Enhancement<br/>Anchor sharp directions while applying amplified step size & Hessian damping to flat subspace"]
    D --> E["Output: Synthesize composite update U_k and update parameters"]
```

### Key Designs

**1. RISHD Formulation: Unifying Preconditioning and Momentum via Riemannian Continuous Dynamics**

Prior research analyzed preconditioning and momentum in isolation, obscuring their synergistic roles in non-convex landscapes. This paper establishes a Riemannian Inertial System with Hessian Damping (RISHD) equipped with a preconditioner-induced metric $F(w)$:
$$\nabla_{\dot{w}_t}^F \dot{w}_t + \alpha_t \dot{w}_t + \beta_t \operatorname{Hess}_F(w_t)\dot{w}_t + \gamma_t \operatorname{grad}_F f(w_t) = 0$$
Decoupling this second-order system into a first-order system reveals that momentum $m_t$ evolves in the cotangent space to aggregate raw gradient forces, while the inverse preconditioner $F(w_t)^{-1}$ maps the accumulated momentum into the tangent space to drive velocity $\dot{w}_t$. This explains the structural necessity in modern optimizers of accumulating momentum before applying preconditioning. Furthermore, the gradient correction term $\beta \nabla f(w_k)$ in Nesterov-type momentum is rigorously identified as the discrete analog of the continuous Hessian damping force $\beta_t \nabla^2 f(w_t)\dot{w}_t$, providing curvature-dependent dissipation that dampens high-frequency oscillations.

**2. Flat-Direction Dynamics Enhancement: Decoupled Amplification of Step Sizes and Damping**

To overcome the slow progression through anisotropic loss valleys, LITE projects updates onto orthogonal subspaces, where $P_k$ denotes the projection onto the sharp subspace and $Q_k = I - P_k$ spans the flat subspace. Along flat directions, LITE introduces an amplification ratio $\chi \ge 1$ and an enhanced Hessian damping coefficient $\beta_2 \ge \beta_1 \ge 0$:
$$u_k = (I - Q_k) F(w_k)^{-1}(m_k + \beta_1 \nabla f(w_k)) + \chi Q_k F(w_k)^{-1}(m_k + \beta_2 \nabla f(w_k))$$
Physically, this increases the driving force coefficient $\gamma_t = \eta_t(1 + \alpha\beta)$ while simultaneously tailoring effective damping to escape non-convex saddle points faster, while maintaining baseline parameters on sharp directions to protect training stability. Theoretically, the authors extend the high-dimensional River-Valley landscape framework, proving that parameter trajectories rapidly attract to a flat manifold $\mathcal{R}$ at an exponential rate, where the Riemannian gradient integral is bounded by $\mathcal{O}(1/(\chi \beta_2))$, guaranteeing faster traversals in flat regions.

**3. Stateless Fast Subspace Filtering: Hardware-Friendly Approximations for Muon and SOAP**

Explicit SVD or full eigendecomposition per step would incur prohibitive overhead. LITE addresses this via state-free, hardware-efficient filtering techniques tailored to specific optimizer families:
- **Muon-LITE**: Leveraging the fact that the Nesterov-corrected momentum covariance $\widetilde{M}_k^\top \widetilde{M}_k$ acts as an effective proxy for $\mathbb{E}[G_k^\top G_k]$, LITE applies a composite Newton-Schulz (NS Polar Express) operator $T_k = \frac{1}{2}\operatorname{NS}(\widetilde{M}_k) + \frac{1}{2}\operatorname{NS}(\frac{\widetilde{M}_k}{\tau_k} - \operatorname{NS}(\widetilde{M}_k))$. A feedback control loop dynamically adjusts a scalar factor $l_k$ to keep $\tau_k$ aligned with the top-$d_s$ singular values, requiring only two extra parallelizable NS iterations per step and incurring a negligible throughput drop of $\approx 1\%$.
- **SOAP-LITE**: Since SOAP explicitly computes eigenvalues $V_k$ in the rotated eigenbasis, LITE applies a soft transition mask $(P_k)_{i,j}$ that linearly interpolates between sharp and flat thresholds, preventing numerical shocks from hard binary cutoffs and entirely eliminating costly PyTorch `top_k` calls.

### Loss & Training
Except for 2D matrix weights in transformer layers optimized by Muon-LITE or SOAP-LITE, embedding, normalization, and output projection layers are optimized with standard AdamW. Hyper-parameter tuning on a 0.25B model establishes the sharp dimension ratio $r_s = d_s / \min(m,n) = 0.1$ for Muon (0.2 for SOAP). For Muon-LITE, optimal settings are $\chi = 2$ (4 for Norm/Emb), $\beta_1 = -0.25$, and $\beta_2 = 1.0$. Both Cosine decay and Warmup-Stable-Decay (WSD: 80% stable, 20% linear decay) schedules are supported.

## Key Experimental Results

### Main Results
On dense LLaMA-2 models across various parameter scales and pre-training corpora (Pile and C4), Muon-LITE consistently achieves lower validation loss than well-tuned Muon baselines. In zero-shot downstream evaluations across 8 common-sense and reasoning benchmarks (ARC-E, ARC-C, PIQA, HellaSwag, BoolQ, WinoGrande, MMLU, TruthfulQA), Muon-LITE shows comprehensive improvements.

| Model Scale / Architecture | Dataset | Metric | Ours (Muon-LITE) | Prev. SOTA (Muon) | Gain / Note |
|---------------------------|---------|--------|-----------------|-------------------|-------------|
| LLaMA 0.25B (10k steps) | Pile | Terminal Loss | 2.086 | 2.110 | -0.024 (Superior convergence) |
| LLaMA 0.5B (10k steps) | Pile | Terminal Loss | 1.838 | 1.854 | -0.016 (Consistent gain) |
| LLaMA 1.3B (10k steps) | Pile | Terminal Loss | 1.638 | 1.652 | -0.014 (Sustained margin) |
| LLaMA 1.3B (25k steps) | Pile | Downstream AVG | **45.49** | 43.44 | **+2.05** (Broad generalization) |
| LLaMA 1.3B (25k steps) | Pile | BoolQ Acc (%) | **60.52** | 52.45 | **+8.07** (Substantial jump) |
| LLaMA 1.3B (25k steps) | Pile | MMLU Acc (%) | **25.15** | 23.76 | **+1.39** (Reasoning boost) |
| QwenMoE 1B (1B total/0.3B act) | Pile (WSD) | Terminal Loss | Outperforms | Baseline | Gap widens during stable phase |

### Ablation Study
Ablations on LLaMA-0.25B isolate the individual effects of learning rate ratio $\chi$ and Hessian damping $\beta_2$, confirming that simultaneously boosting both factors along flat directions is necessary for peak performance.

| Config | Terminal Loss | Note |
|--------|--------------|------|
| **Muon-LITE (full model: $\chi=2, \beta_2=1.0$)** | **2.086** | Full strategy: joint boost of flat step size & damping |
| Muon-LITE-L (step size only: $\chi=2, \beta_2=0$) | 2.096 | Lacks Hessian damping; reduced loss benefit |
| Muon-LITE-H (damping only: $\chi=1, \beta_2=2.0$) | 2.094 | Lacks driving force amplification; suboptimal |
| Uniform Damping ($\beta_{1,2} = 0.5$ across all space) | 2.113 | Sharp directions over-damped; worse than baseline |
| Uniform Damping ($\beta_{1,2} = 1.0$ across all space) | 2.129 | Excessive damping destabilizes sharp directions |
| Baseline (Muon: $\chi=1, \beta_{1,2}=0$) | 2.110 | Standard isotropic update baseline |

### Key Findings
- **Synergy of Dual Mechanisms**: Increasing only step size (LITE-L) or only Hessian damping (LITE-H) yields partial improvements, but combining them delivers the lowest loss, confirming continuous-time predictions regarding force $\gamma$ and damping $\beta$.
- **Sharp Directions Require Conservative Updates**: Applying flat-direction damping levels ($\beta_{1,2} \ge 0.5$) uniformly across all directions degrades loss beyond the vanilla baseline, proving the necessity of subspace-decoupled adjustments.
- **2× Speedup in Extended Training**: When training horizon expands to $100\times$ parameter-count tokens, Muon-LITE matches Muon's terminal loss in half the training steps, demonstrating superior scaling law efficiency.

## Highlights & Insights
- **Unified Dynamical Perspective**: Formulates popular matrix and vector adaptive optimizers into a single Riemannian ODE framework with Hessian damping, reconciling preconditioning and momentum mechanics.
- **Stateless Subspace Filtering**: Constructs projection filters using lightweight composite Newton-Schulz iterations, bypassing SVD and stateful memory tracking with only a $\approx 1\%$ throughput impact.
- **Curvature-Targeted Acceleration**: Avoids risky aggressive steps along high-curvature directions, selectively accelerating only the slow, loss-dominating flat directions.

## Limitations & Future Work
- **Static Hyper-parameter Heuristics**: The subspace dimension ratio $r_s$, multiplier $\chi$, and damping $\beta_2$ are currently selected via grid search on smaller models; dynamic, curvature-driven self-adaptive tuning remains an open problem.
- **Excluded Layers**: Numerical instability prevents accelerating output heads and embedding layers directly with Muon-LITE; further exploration into low-precision formats (FP4/FP8) is warranted.

## Related Work & Insights
- **vs Muon / SOAP**: Baseline methods whiten gradient matrices to mitigate conditioning issues but execute isotropic steps; LITE adds an orthogonal, curvature-aware acceleration layer on top of their preconditioners.
- **vs MARS / Lion / N-AdamW**: These optimizers incorporate Nesterov damping in Euclidean space, but tie damping coefficients strictly to EMA decay parameters; LITE decouples this parameterization and tailors it anisotropically.
- **vs Subspace Learning Rate Scaling (BSFA, etc.)**: While prior methods only rescale learning rates, LITE is the first to introduce curvature-aware momentum damping adjustments into the flat subspace.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous Riemannian ODE framework and proposes an elegant flat-direction enhancement strategy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning Dense and MoE models, C4 and Pile corpora, Cosine/WSD schedules, and 8 downstream tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid theoretical progression from physical intuition to formal high-dimensional River-Valley proofs.
- Value: ⭐⭐⭐⭐⭐ Highly practical, drop-in acceleration with minimal throughput penalty, addressing core efficiency challenges in foundation model pre-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] The Sharpness Disparity Principle in Transformers for Accelerating Language Model Pre-Training](https://en.papernotes.org/ICML2025/llm_pretraining/the_sharpness_disparity_principle_in_transformers_for_accelerating_language_mode/)
- [\[NeurIPS 2026\] ReCoVer: Resilient LLM Pre-Training System via Fault-Tolerant Collective and Versatile Workload](https://en.papernotes.org/NeurIPS2026/llm_pretraining/recover_resilient_llm_pre-training_system_via_fault-tolerant_collective_and_vers/)
- [\[NeurIPS 2026\] Synthetic Pre-Pre-Training Improves Language Model Robustness to Noisy Pre-Training Data](https://en.papernotes.org/NeurIPS2026/llm_pretraining/synthetic_pre-pre-training_improves_language_model_robustness_to_noisy_pre-train/)
- [\[NeurIPS 2026\] On Neural Scaling Laws for Weather Emulation through Continual Training](https://en.papernotes.org/NeurIPS2026/llm_pretraining/on_neural_scaling_laws_for_weather_emulation_through_continual_training/)
- [\[ACL 2025\] Improving Continual Pre-training Through Seamless Data Packing](../../ACL2025/llm_pretraining/improving_continual_pre-training_through_seamless_data_packing.md)

</div>

<!-- RELATED:END -->
