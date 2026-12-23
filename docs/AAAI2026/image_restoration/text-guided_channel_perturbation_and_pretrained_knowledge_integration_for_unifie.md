---
title: >-
  [Paper Note] Text-Guided Channel Perturbation and Pretrained Knowledge Integration for Unified Multi-Modality Image Fusion
description: >-
  [AAAI2026][Image Restoration][Multi-modality image fusion] This paper proposes UP-Fusion, a unified multi-modality image fusion framework comprising three modules — Semantic-aware Channel Pruning Module (SCPM), Geometric Affine Modulation (GAM), and CLIP Text-guided Channel Perturbation Module (TCPM) — that employs a single set of weights (trained solely on infrared-visible data) to simultaneously handle both IVIF and medical image fusion tasks…
tags:
  - "AAAI2026"
  - "Image Restoration"
  - "Multi-modality image fusion"
  - "unified model"
  - "channel perturbation"
  - "CLIP text guidance"
  - "pretrained knowledge"
date: 2026-05-08
content_hash: 1156b4a5c8040fcc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2026/image_restoration/text-guided_channel_perturbation_and_pretrained_knowledge_integration_for_unifie/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2026/image_restoration/text-guided_channel_perturbation_and_pretrained_knowledge_integration_for_unifie/) for clean math rendering, diagrams, and cross-venue search.

# Text-Guided Channel Perturbation and Pretrained Knowledge Integration for Unified Multi-Modality Image Fusion

**Conference**: AAAI2026
**arXiv**: [2511.12432](https://arxiv.org/abs/2511.12432)  
**Code**: To be confirmed  
**Area**: Image Restoration  
**Keywords**: Multi-modality image fusion, unified model, channel perturbation, CLIP text guidance, pretrained knowledge  
**Web**: [https://en.papernotes.org/AAAI2026/image_restoration/text-guided_channel_perturbation_and_pretrained_knowledge_integration_for_unifie/](https://en.papernotes.org/AAAI2026/image_restoration/text-guided_channel_perturbation_and_pretrained_knowledge_integration_for_unifie/)  

## TL;DR
This paper proposes UP-Fusion, a unified multi-modality image fusion framework comprising three modules — Semantic-aware Channel Pruning Module (SCPM), Geometric Affine Modulation (GAM), and CLIP Text-guided Channel Perturbation Module (TCPM) — that employs a single set of weights (trained solely on infrared-visible data) to simultaneously handle both IVIF and medical image fusion tasks, achieving state-of-the-art performance on both.

## Background & Motivation

**Background**: Multi-modality image fusion encompasses two major categories: infrared-visible image fusion (IVIF) and medical image fusion (MEIF). Existing methods typically design task-specific models for each category, lacking a unified framework.

**Limitations of Prior Work**: (1) Task-specific models fail to generalize across modalities — IVIF models perform poorly on medical fusion and vice versa; (2) unified methods either sacrifice fusion quality or require multi-task training data; (3) direct injection of modality features tends to cause modality overfitting.

**Key Challenge**: How can a single model with a single set of weights simultaneously handle multiple modality combinations while maintaining quality across different fusion tasks?

**Goal**: To build a unified framework that, trained on only a single task (IVIF), generalizes to other modality fusion tasks.

**Key Insight**: Reducing modality dependence through channel perturbation (rather than direct feature injection), and leveraging pretrained knowledge (ConvNeXt + CLIP) to provide cross-task generalization capability.

**Core Idea**: Channel perturbation combined with pretrained knowledge enables "modality-agnostic" unified fusion.

## Method

### Overall Architecture
A Transformer encoder-decoder architecture (4 encoding / 4 decoding layers). After the encoder extracts multi-modality features, SCPM performs semantic-aware channel pruning, GAM applies geometric affine modulation, and TCPM conducts text-guided channel perturbation. Training is performed solely on LLVIP (infrared-visible).

### Key Designs

1. **Semantic-aware Channel Pruning Module (SCPM)**:

    - **Function**: Guides channel selection using pretrained semantic knowledge.
    - **Mechanism**: An SE-block computes channel importance $\omega_C$; a pretrained ConvNeXt extracts semantic features mapped to $\omega_S$; the fused weight is $\omega_F = \omega_C + \alpha \cdot \sigma(\omega_S)$ (with learnable $\alpha$). Top-k selection retains 70% of channels, with a 1×1 convolution expanding back to the original dimension.
    - **Design Motivation**: ConvNeXt's semantic priors facilitate correct channel selection across different modalities, serving as a key enabler of cross-task generalization.

2. **Geometric Affine Modulation Module (GAM)**:

    - **Function**: Adapts fused features to the geometric characteristics of each modality.
    - **Mechanism**: Global average pooling is applied to raw modality features; two 1×1 convolution layers generate scale $\gamma$ and shift $\beta$; the affine transform is applied as $F_O^M = Fuse^M \cdot (1 + \gamma) + \beta$.
    - **Design Motivation**: Affine transformation rather than direct feature injection is employed to avoid modality overfitting.

3. **Text-guided Channel Perturbation Module (TCPM)**:

    - **Function**: Guides channel rearrangement using CLIP text features.
    - **Mechanism**: Multi-modality features are concatenated → channel attention selects top 50% → a 1×1 convolution expands to 2× channels → CLIP encodes text → linear mapping → bootstrap weights → channel rearrangement → self-attention (perturbed features as Q, original as K/V).
    - **Design Motivation**: Channel perturbation is less prone to overfitting specific modalities than direct conditioning.

### Loss & Training
$L_T = L_{grad} + L_{l_1}$. Training is conducted solely on LLVIP for 100 epochs with resolution 192×192, Adam optimizer, and LR decayed from 0.0001 to 0.00001 via cosine annealing.

## Key Experimental Results

### Main Results (Infrared-Visible Fusion)

| Method | MSRS $Q_P$ | MSRS VIF | LLVIP VIF | M3FD VIF |
|------|-----------|---------|----------|---------|
| SAGE | 0.5210 | 0.4359 | 0.3590 | 0.4110 |
| TDFusion | 0.5529 | 0.4257 | 0.3577 | 0.4041 |
| **UP-Fusion** | **0.5671** | **0.4587** | **0.3817** | **0.4582** |

### Medical Fusion (Surpassing Task-Specific Methods)

| Method | Harvard $Q_P$ | Harvard VIF |
|------|-------------|------------|
| ALMFnet (dedicated) | 0.5434 | 0.3003 |
| **UP-Fusion** | **0.5665** | **0.3190** |

### Ablation Study

| Variant | $Q_P$ | VIF | SSIM |
|------|------|-----|------|
| w/o SCPM | 0.5343 | 0.3046 | 0.2645 |
| w/o TCPM | 0.5221 | 0.3016 | 0.2824 |
| **UP-Fusion** | **0.5665** | **0.3190** | **0.3639** |

### Key Findings
- Training on IVIF alone is sufficient to surpass dedicated MEIF methods.
- TCPM is the most critical module — removing it causes a $Q_P$ drop of 0.044.
- Downstream tasks also achieve top performance: segmentation mIoU 78.28, detection mAP@0.5 0.841.

## Highlights & Insights
- **"Train on one task, generalize to many"** is the primary contribution: channel perturbation combined with pretrained knowledge achieves genuine modality-agnosticism.
- **Channel perturbation as a substitute for direct conditioning**: rather than directly injecting modality features, the method indirectly influences representations through channel rearrangement, elegantly avoiding overfitting.

## Limitations & Future Work
- CLIP text guidance requires a text description for each fusion task, limiting the degree of automation.
- Validation is restricted to infrared-visible and medical fusion; performance on remote sensing fusion tasks such as SAR or multispectral imagery remains unknown.
- The 70% retention rate in SCPM and the 50% rate in TCPM are fixed hyperparameters.

## Related Work & Insights
- **vs. EMMA**: EMMA achieves unified fusion but requires multi-task training data, whereas UP-Fusion requires only single-task training.
- **vs. TDFusion**: TDFusion employs text-driven fusion but remains modality-specific; UP-Fusion's channel perturbation is more modality-agnostic.

## Rating
- **Novelty**: ⭐⭐⭐⭐ The combination of channel perturbation, CLIP text guidance, and pretrained knowledge enables multi-task generalization from single-task training.
- **Experimental Thoroughness**: ⭐⭐⭐⭐⭐ IVIF (3 datasets) + MEIF (2 datasets) + downstream tasks + detailed ablation studies.
- **Writing Quality**: ⭐⭐⭐⭐ Module design is clearly presented.
- **Value**: ⭐⭐⭐⭐ The unified fusion framework has direct practical value for industrial applications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] DiTASK: Multi-Task Fine-Tuning with Diffeomorphic Transformations](../../CVPR2025/physics/ditask_multi-task_fine-tuning_with_diffeomorphic_transformations.md)
- [\[NeurIPS 2025\] Memory-Integrated Reconfigurable Adapters: A Unified Framework for Settings with Multiple Tasks](../../NeurIPS2025/physics/memory-integrated_reconfigurable_adapters_a_unified_framework_for_settings_with_.md)
- [\[CVPR 2025\] ABC-Former: Auxiliary Bimodal Cross-domain Transformer with Interactive Channel Attention](../../CVPR2025/image_restoration/abc-former_auxiliary_bimodal_cross-domain_transformer_with_interactive_channel_a.md)
- [\[AAAI 2026\] Balancing Multimodal Domain Generalization via Gradient Modulation and Projection](../physics/balancing_multimodal_domain_generalization_via_gradient_modulation_and_projectio.md)
- [\[AAAI 2026\] Task Aware Modulation Using Representation Learning for Upscaling of Terrestrial Carbon Fluxes](../physics/task_aware_modulation_using_representation_learning_for_upsaling_of_terrestrial_.md)

</div>

<!-- RELATED:END -->
