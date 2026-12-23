---
title: >-
  [Paper Note] ProPL: Universal Semi-Supervised Ultrasound Image Segmentation via Prompt-Guided Pseudo-Labeling
description: >-
  [AAAI 2026][Medical Imaging][universal segmentation] ProPL is proposed as a framework that, for the first time, achieves universal semi-supervised ultrasound image segmentation via a shared visual encoder, prompt-guided dual decoders, and uncertainty-driven pseudo-label calibration. With only 1/16 labeled data across 5 organs and 8 tasks, it surpasses fully supervised methods by 5.18% mDice.
tags:
  - "AAAI 2026"
  - "Medical Imaging"
  - "universal segmentation"
  - "semi-supervised learning"
  - "pseudo-labeling"
  - "prompt guidance"
  - "ultrasound imaging"
date: 2026-05-08
content_hash: 01b83930136183b6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/) for clean math rendering, diagrams, and cross-venue search.

# ProPL: Universal Semi-Supervised Ultrasound Image Segmentation via Prompt-Guided Pseudo-Labeling

**Conference**: AAAI 2026
**arXiv**: [2511.15057](https://arxiv.org/abs/2511.15057)  
**Code**: [https://github.com/WUTCM-Lab/ProPL](https://github.com/WUTCM-Lab/ProPL)  
**Area**: Medical Imaging / Ultrasound Segmentation
**Keywords**: universal segmentation, semi-supervised learning, pseudo-labeling, prompt guidance, ultrasound imaging  
**Web**: [https://en.papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/](https://en.papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/)  

## TL;DR

ProPL tells the decoder what to segment with a text prompt, then lets two decoders learn from each other's filtered high-confidence pseudo-labels, reaching 80.35% mDice with only 1/16 of the data labeled across eight ultrasound segmentation tasks and five anatomical categories—0.97 percentage points above UniMatch, the strongest baseline in the table.

## Background & Motivation

Speckle, acoustic shadows, and imaging artifacts can obscure tissue boundaries in ultrasound, making pixel-level annotation slow and hard to standardize. Training a separate model for each segmentation task also requires a separate set of annotations for each task. Universal frameworks such as DoDNet and UniSeg share a model across tasks but rely on labeled training data. Single-task semi-supervised methods can use unlabeled images, but do not address how one model should distinguish among multiple tasks.

Combining the two approaches raises separate questions. Which region should the shared visual features delineate for this task? And without a human-annotated mask, which of the model's own predictions are trustworthy enough for training? **ProPL uses natural-language prompts to distinguish segmentation targets and decoder disagreement to identify less reliable regions, so only higher-confidence pseudo-labels are passed between decoders as supervision.**

## Method

### Overall Architecture

The shared ConvNeXt-Tiny encoder extracts visual features from an ultrasound image, and the standard decoder and prompt decoder make separate predictions. Prompting-upon-Decoding gives the second branch a BERT-encoded task description that conditions decoding on the target. During training, Uncertainty-driven Pseudo-Label Calibration compares both outputs and retains relatively trustworthy regions, allowing predictions from one branch to supervise the other after filtering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Ultrasound image"] --> E["Shared ConvNeXt-Tiny encoder"]
    E --> S["Standard decoder prediction"]
    E --> P["Prompting-upon-Decoding<br/>Prompt decoder prediction"]
    T["BERT-encoded task text"] --> P
    S --> U["Uncertainty-driven<br/>Pseudo-Label Calibration"]
    P --> U
    U --> M["High-confidence pseudo-labels<br/>Supervise the opposite branch"]
```

### Key Designs

**1. Prompting-upon-Decoding (PuD): Use the task description to select the target**

The shared encoder need not learn separate visual features for each task, but the prompt decoder still needs to know which region to delineate. BERT encodes the task description; a 1D convolution and a linear projection align its dimensions. Multi-head cross-attention uses the current decoding features as queries and the prompt as keys and values, then adds the result back to the visual features:

$\bm{h}_k = \bm{z}_k' + \alpha \cdot \text{MHCA}(Q=\bm{z}_k', K=\bm{\tau}, V=\bm{\tau})$.

The learnable coefficient $\alpha$ controls how much the prompt influences decoding. Unlike a one-hot task identifier, the description supplies semantic information that the decoder can match against visual features.

**2. Uncertainty-driven Pseudo-Label Calibration (UPLC): Keep disagreement from becoming supervision**

Without a human-annotated mask, training one branch directly on the other's predictions can propagate errors. ProPL treats disagreement between the two decoders at corresponding regions as a sign of uncertainty. It excludes lower-agreement regions and uses only the high-confidence regions that pass filtering for cross-branch pseudo-label supervision. This addresses unreliable pseudo-labels rather than a lack of task information; agreement is still not a guarantee of correctness.

## Key Experimental Results

### Main Results (1/16 Labeled Data)

| Method Type | Method | mDice% | mIoU% |
|-------------|--------|--------|-------|
| Single-task supervised | U-Net | 75.17 | 64.76 |
| Single-task semi-supervised | UniMatch | 79.38 | 69.66 |
| Universal supervised | DoDNet | 62.99 | 50.04 |
| Universal supervised | CLIP-UM | 63.70 | 51.27 |
| **Universal semi-supervised** | **ProPL** | **80.35** | **70.63** |

### Different Labeling Ratios

| Labeling Ratio | ProPL mDice | Gain over Runner-up |
|----------------|-------------|---------------------|
| 1/16 | 80.35% | +0.97% |
| 1/8 | 82.56% | +2.2% |
| 1/4 | 83.70% | +1.32% |

### Ablation Study (1/16)

| Configuration | mDice | mIoU |
|---------------|-------|------|
| w/o prompt (PuD) | 60.76 | 52.57 |
| w/o UPLC | 77.85 | 67.23 |
| Full ProPL | **80.35** | **70.63** |

### Key Findings
- Removing task prompts causes a **19.59%** drop in mDice (80.35→60.76), underscoring the critical role of prompts in universal models.
- UPLC contributes a 2.5% mDice improvement, confirming the effectiveness of uncertainty-based pseudo-label filtering.
- ProPL requires only 712 MB of GPU memory and dominates the performance–efficiency Pareto frontier over all baselines.
- Universal supervised methods (DoDNet, CLIP-UM) perform poorly on ultrasound data (~63% mDice), indicating that universal models benefit substantially from semi-supervised augmentation.

## Highlights & Insights
- **First formulation of "universal semi-supervised ultrasound segmentation"**: integrates multi-organ multi-task generality with the practical constraint of limited annotations.
- **Textual prompts vs. one-hot/learnable prompts**: textual prompts add only 18 s/epoch overhead but provide substantially richer semantics; their removal causes model collapse.
- **Dual-decoder mutual learning**: high-confidence predictions from one decoder serve as pseudo-labels for the other, with inter-decoder disagreement used to estimate uncertainty.

## Limitations & Future Work
- The dataset covers only 2D ultrasound images and does not extend to 3D volumetric ultrasound.
- Prompt templates require manual design; automated prompt generation may yield further improvements.
- The threshold in UPLC requires manual tuning; adaptive threshold strategies warrant further exploration.
- Cross-modality generalization (e.g., whether the framework transfers to CT/MRI) remains unvalidated.

## Related Work & Insights
- **vs. UniMatch (semi-supervised)**: UniMatch is the single-task semi-supervised state of the art; ProPL surpasses it by 0.97% in the universal setting.
- **vs. DoDNet/UniSeg (universal supervised)**: These methods perform poorly on ultrasound data; ProPL compensates for annotation scarcity through semi-supervised learning.
- **vs. SAM-based methods**: SAM-based approaches require additional interactive prompts (points, scribbles), whereas ProPL requires only textual task descriptions.

## Rating
- **Novelty**: ⭐⭐⭐⭐ First definition of universal semi-supervised ultrasound segmentation with a well-motivated framework design.
- **Experimental Thoroughness**: ⭐⭐⭐⭐⭐ Eight tasks, multiple labeling ratios, detailed ablations, and efficiency analysis.
- **Writing Quality**: ⭐⭐⭐⭐ Problem formulation is clear and contributions are well-articulated.
- **Value**: ⭐⭐⭐⭐ Both the dataset and the framework offer practical contributions to clinical ultrasound segmentation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] K-Prism: A Knowledge-Guided and Prompt Integrated Universal Medical Image Segmentation Model](../../ICLR2026/medical_imaging/k-prism_a_knowledge-guided_and_prompt_integrated_universal_medical_image_segment.md)
- [\[AAAI 2026\] Bidirectional Channel-selective Semantic Interaction for Semi-Supervised Medical Segmentation](bidirectional_channel-selective_semantic_interaction_for_semi-supervised_medical.md)
- [\[CVPR 2025\] A Semi-Supervised Framework for Breast Ultrasound Segmentation with Training-Free Pseudo-Label Generation and Label Refinement](../../CVPR2025/medical_imaging/a_semi-supervised_framework_for_breast_ultrasound_segmentation_with_training-fre.md)
- [\[AAAI 2026\] DeNAS-ViT: Data Efficient NAS-Optimized Vision Transformer for Ultrasound Image Segmentation](denas-vit_data_efficient_nas-optimized_vision_transformer_for_ultrasound_image_s.md)
- [\[AAAI 2026\] DualFete: Revisiting Teacher-Student Interactions from a Feedback Perspective for Semi-supervised Medical Image Segmentation](dualfete_revisiting_teacher-student_interactions_from_a_feedback_perspective_for.md)

</div>

<!-- RELATED:END -->
