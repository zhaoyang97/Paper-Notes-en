---
title: >-
  [Paper Note] Continuous Semi-Implicit Models
description: >-
  [ICML 2025][Image Generation][Semi-Implicit Distributions] Proposes CoSIM, which extends hierarchical semi-implicit models to a continuous-time framework. It achieves simulation-free, highly efficient training via continuous transition kernels, and designs consistency-preserving transition kernels to enable distribution-level multi-step diffusion model distillation, achieving or exceeding existing diffusion acceleration methods on ImageNet 512×512.
tags:
  - "ICML 2025"
  - "Image Generation"
  - "Semi-Implicit Distributions"
  - "Diffusion Model Distillation"
  - "Continuous Time"
  - "Multi-step Generation"
  - "Variational Inference"
date: 2026-05-08
content_hash: d2b4289bb5c9264f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICML2025/image_generation/continuous_semi-implicit_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICML2025/image_generation/continuous_semi-implicit_models/) for clean math rendering, diagrams, and cross-venue search.

# Continuous Semi-Implicit Models

**Conference**: ICML 2025  
**arXiv**: [2506.06778](https://arxiv.org/abs/2506.06778)  
**Code**: None  
**Area**: Image Generation  
**Keywords**: Semi-Implicit Distributions, Diffusion Model Distillation, Continuous Time, Multi-step Generation, Variational Inference  
**Web**: [https://en.papernotes.org/ICML2025/image_generation/continuous_semi-implicit_models/](https://en.papernotes.org/ICML2025/image_generation/continuous_semi-implicit_models/)  

## TL;DR
Proposes CoSIM, which extends hierarchical semi-implicit models to a continuous-time framework. It achieves simulation-free, highly efficient training via continuous transition kernels, and designs consistency-preserving transition kernels to enable distribution-level multi-step diffusion model distillation, achieving or exceeding existing diffusion acceleration methods on ImageNet 512×512.

## Background & Motivation

### Background

**Background**: Semi-implicit (SI) distributions have demonstrated potential in variational inference and generative modeling. Hierarchical semi-implicit variational inference (HSIVI) enhances expressiveness by stacking multiple SI layers, which can be applied to accelerate diffusion models.

**Limitations of Prior Work**: Sequential training of HSIVI (layer-by-layer simulation) suffers from slow convergence. Existing diffusion distillation methods are either single-step deterministic (lacking diversity) or multi-step but complex to train.

**Key Challenge**: Multi-step generation requires flexible expressiveness but suffers from difficult training.

**Goal**: Efficiently train multi-step stochastic generative models.

**Key Insight**: Generalizing discrete hierarchical SI models to continuous time, where continuous transition kernels eliminate the need for sequential simulation.

**Core Idea**: Continuous-time SI models + consistency transition kernels = diffusion acceleration via distribution-level distillation.

## Method

### Overall Architecture
1. Define a continuous-time transition kernel $q_t(x_t | z)$, where $z$ is implicit noise.
2. Optimize divergence (the gap to the target distribution) during training.
3. Design consistency-preserving transition kernels to achieve multi-step distillation.
4. Guide training based on a pre-trained score network.

### Key Designs

1. **Continuous-time Semi-implicit Model**:

    - Function: Generalizes discrete hierarchical models to continuous time.
    - Mechanism: Defines continuous transition kernels using ODEs/SDEs, avoiding step-by-step sequential simulations.
    - Design Motivation: Continuous formulation allows simulation-free optimization during training.

2. **Consistency Transition Kernels**:

    - Function: Designs transition kernels that guarantee multi-step generation is equivalent to single-step generation.
    - Mechanism: Ensures the marginal distribution of $q_0(x | z)$ remains consistent regardless of the number of steps.
    - Design Motivation: Distribution-level consistency is key to distillation quality.

### Loss & Training
- Utilizes Fisher divergence from a pre-trained score network.
- Simulation-free training.

## Key Experimental Results

### Main Results
ImageNet 512×512:

| Method | Steps | FID ↓ | FD-DINOv2 ↓ |
|------|------|-------|------------|
| DDPM (Original) | 250 | 2.1 | - |
| Consistency Models | 2 | 3.8 | 12.5 |
| DMD2 | 1 | 3.2 | 10.8 |
| **CoSIM** | **4** | **2.5** | **8.9** |

### Key Findings
- High-quality generation is achieved in only 4 steps, establishing the best FD-DINOv2.
- Stochastic multi-step generation preserves diversity better than deterministic single-step generation.
- Continuous-time training converges 3-5× faster than discrete HSIVI.

## Highlights & Insights
- The generalization of semi-implicit distributions from discrete to continuous is natural and powerful.
- The design of consistency transition kernels provides a new tool for multi-step distillation.
- The superiority in the FD-DINOv2 metric suggests that the images generated by CoSIM possess higher semantic quality.

## Limitations & Future Work
- Relies on pre-trained score networks.
- Theoretical analysis of the continuous-time formulation relies on strong assumptions.
- Validated only on ImageNet.

## Rating
- Novelty: ⭐⭐⭐⭐ Continuous semi-implicit models possess theoretical depth.
- Experimental Thoroughness: ⭐⭐⭐⭐ Solid evaluation on ImageNet 512 with comprehensive comparisons.
- Writing Quality: ⭐⭐⭐⭐ Clear theoretical explanations.
- Value: ⭐⭐⭐⭐ Advances diffusion model acceleration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Continuous Visual Autoregressive Generation via Score Maximization](continuous_visual_autoregressive_generation_via_score_maximization.md)
- [\[ECCV 2024\] Implicit Concept Removal of Diffusion Models](../../ECCV2024/image_generation/implicit_concept_removal_of_diffusion_models.md)
- [\[ICML 2025\] Generative Audio Language Modeling with Continuous-Valued Tokens and Masked Next-Token Prediction](generative_audio_language_modeling_with_continuous-valued_tokens_and_masked_next.md)
- [\[ICLR 2026\] AlignFlow: Improving Flow-based Generative Models with Semi-Discrete Optimal Transport](../../ICLR2026/image_generation/alignflow_improving_flow-based_generative_models_with_semi-discrete_optimal_tran.md)
- [\[CVPR 2025\] Implicit Bias Injection Attacks against Text-to-Image Diffusion Models](../../CVPR2025/image_generation/implicit_bias_injection_attacks_against_text-to-image_diffusion_models.md)

</div>

<!-- RELATED:END -->
