---
title: >-
  [Paper Note] LaCoOT: Layer Collapse through Optimal Transport
description: >-
  [ICCV2025][optimal transport] This paper proposes LaCoOT, an optimal transport-based regularization strategy that minimizes the Max-Sliced Wasserstein distance between intermediate feature distributions within a network during training, enabling the removal of entire layers post-training while maintaining performance and significantly reducing model depth and inference time.
tags:
  - "ICCV2025"
  - "optimal transport"
  - "layer removal"
  - "depth reduction"
  - "Max-Sliced Wasserstein distance"
  - "model compression"
date: 2026-05-08
content_hash: 5e8b693c38b63cb4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICCV2025/others/lacoot_layer_collapse_through_optimal_transport/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICCV2025/others/lacoot_layer_collapse_through_optimal_transport/) for clean math rendering, diagrams, and cross-venue search.

# LaCoOT: Layer Collapse through Optimal Transport

**Conference**: ICCV2025
**arXiv**: [2406.08933](https://arxiv.org/abs/2406.08933)  
**Code**: [VGCQ/LaCoOT](https://github.com/VGCQ/LaCoOT)  
**Area**: Other
**Keywords**: optimal transport, layer removal, depth reduction, Max-Sliced Wasserstein distance, model compression  
**Web**: [https://en.papernotes.org/ICCV2025/others/lacoot_layer_collapse_through_optimal_transport/](https://en.papernotes.org/ICCV2025/others/lacoot_layer_collapse_through_optimal_transport/)  

## TL;DR

This paper proposes LaCoOT, an optimal transport-based regularization strategy that minimizes the Max-Sliced Wasserstein distance between intermediate feature distributions within a network during training, enabling the removal of entire layers post-training while maintaining performance and significantly reducing model depth and inference time.

## Background & Motivation

### Computational Challenges of Foundation Models

The rise of foundation models (CLIP, Stable Diffusion, DiT, etc.) has introduced substantial computational overhead. Training a generative model incurs carbon emissions equivalent to driving 10 km, while generating 10k samples corresponds to 160 km. Although training costs are high, inference costs across countless end users multiply further once models are released publicly.

### Limitations of Prior Work

Mainstream complexity reduction methods include:
- **Unstructured pruning**: Yields little practical speedup on general-purpose hardware.
- **Structured pruning** (channel/filter pruning): Marginal benefits on modern parallel computing architectures; the true bottleneck is the **critical path length**.
- **Knowledge distillation to shallow student models**: Target architecture is unknown and may incur performance degradation.

### Challenges in Network Depth Reduction

Existing depth reduction methods primarily merge adjacent linear layers by removing nonlinear activations:
- **Layer Folding**: Replaces ReLU with PReLU to assess whether nonlinearities can be discarded.
- **EGP**: Prioritizes pruning layers with low nonlinearity utilization based on entropy metrics.
- **NEPENTHE**: Improves the entropy estimator used in EGP.
- **EASIER**: Evaluates the impact of removing nonlinearities using a validation set.

However, these methods share fundamental problems:
1. In ResNet architectures, when the second convolutional layer uses padding, no closed-form solution exists for merging two adjacent convolutional layers.
2. Layer fusion after removing activations at residual connections is infeasible.
3. They rely on iterative search, incurring large computational overhead (EASIER requires 34 training runs per target).

## Method

### Mechanism

Rather than relying on activation linearization and layer merging, LaCoOT directly minimizes the discrepancy between input and output feature distributions of each network block during training. After training, blocks with the smallest discrepancy can be removed entirely, as they approximate identity mappings.

### Regularization Strategy

The DNN is represented as a cascade of blocks, each with an input feature distribution and an output feature distribution.

**OT Regularization Term**: The average Max-Sliced Wasserstein distance across all blocks is used as a training regularizer. The Max-Sliced Wasserstein distance is the maximum-projection variant of the 2-Wasserstein distance, admits a closed-form solution, and is free from the curse of dimensionality.

**Overall Training Objective**: Task loss + regularization coefficient × OT regularization term. The regularization coefficient controls the strength: larger values allow more layers to be removed but may affect performance.

### Layer Removal Procedure

1. Train the network with regularization and evaluate performance.
2. Compute the Max-Sliced Wasserstein distance for each block.
3. Identify the block with the smallest distance and replace it with an Identity mapping.
4. Re-evaluate; if the performance drop does not exceed the threshold, continue removing the next block.
5. Stop when the performance drop exceeds the threshold.

### Theoretical Analysis

**Soft 1-Lipschitz Constraint**: The regularization is equivalent to imposing an orthogonality constraint on the block Jacobians, realizing a per-block soft 1-Lipschitz constraint. Prior work shows that 1-Lipschitz constraints do not limit the classification expressiveness of a network and can improve generalization.

**Stationary Point Analysis**: The loss and the regularization term act in opposition — unconstrained DNNs tend to introduce unnecessary distributional changes in intermediate layers. Regularization guides the network toward the "shortest path," eliminating redundant distributional shifts.

**Triangle Inequality Lower Bound**: The distance between the input distribution and the ground-truth distribution defines a tight lower bound on the regularization value, ensuring the network retains the minimum necessary distributional transformation capacity without underfitting.

## Key Experimental Results

### Experimental Setup

- **Classification models**: ResNet-18, MobileNetV2, Swin-T
- **Classification datasets**: CIFAR-10, Tiny-ImageNet-200, PACS, VLCS, Flowers-102, DTD, Aircraft
- **Generative model**: DiT-XL/2 (fine-tuned on ImageNet)
- **Baselines**: Layer Folding, EGP, NEPENTHE, EASIER

### Main Results

Critical path length and performance on CIFAR-10 + ResNet-18:

| Method | Top-1 Acc. | MACs (M) | Inference Time (ms) | Training Time |
|--------|-----------|----------|---------------------|---------------|
| Original | 91.77% | 140.19 | 7.90 | 30 min |
| Layer Folding | 88.76% | 147.53 | 9.89 | 160 min |
| EGP | 90.64% | 140.19 | 7.62 | 376 min |
| NEPENTHE | 89.26% | 140.19 | 7.71 | 288 min |
| EASIER | 90.35% | 140.19 | 7.07 | 533 min |
| **LaCoOT** | **90.99%** | **64.69** | **4.78** | **40 min** |

Key findings:

1. **MACs reduced by half**: LaCoOT reduces MACs from 140M to 65M (−54%), while baseline methods show virtually no reduction due to the inability to merge layers.
2. **40% inference speedup**: 4.78 ms vs. 7.90 ms.
3. **Highest training efficiency**: 40 min vs. 533 min for EASIER (13× faster).
4. **Minimal performance loss**: 90.99% vs. the original 91.77%, a drop of only 0.78%.

### Generative Model: DiT-XL/2

Fine-tuning DiT-XL/2 on ImageNet for only 5k steps:

- Upon removing 2 DiT blocks, LaCoOT achieves an FID-50k of 56.2, compared to 118.6 without regularization (LaCoOT halves the FID).
- Generated image quality is substantially better preserved — without regularization, content collapses entirely.

### Key Findings (Cross-Architecture)

- Swin-T on Tiny-ImageNet-200: LaCoOT outperforms baselines by 10% at the same critical path length.
- MobileNetV2: On this already highly optimized architecture, EASIER performs marginally better, but requires 20× the training time.
- EGP fails completely on MobileNetV2, pruning the final layer before the classification head in the first iteration and severing the information flow.

### Ablation Study

- **Without regularization**: Max-Sliced Wasserstein distance is not a reliable block importance metric and performs no better than random removal.
- **Regularization coefficient = 5**: Nearly half of the blocks can be removed with negligible performance loss.
- LaCoOT's metric outperforms both Block Influence (individual removal trials) and random baselines.

## Highlights & Insights

### Highlights

- **Entire layers are removed** rather than only nonlinearities, genuinely reducing critical path length.
- **Architecture-agnostic**: Applicable to ResNet, Swin, MobileNet, DiT, and other architectures.
- **Single training run**: An order of magnitude more efficient than iterative methods such as EASIER.
- **Scalable to foundation models**: Applicable to DiT with only a small number of fine-tuning steps.

### Limitations & Future Work

- Limited effectiveness on already under-fitted efficient architectures (e.g., MobileNetV2 on Tiny-ImageNet).
- Applicable only to blocks with matching input and output dimensions; cross-dimension blocks require future exploration via Gromov-Wasserstein distance.
- No retraining is performed after layer removal; incorporating a healing phase could further recover performance.

## Personal Reflections

1. Using optimal transport to quantify layer "redundancy" is conceptually natural — if the input and output distributions of a layer are nearly identical, it is effectively an identity mapping.
2. LaCoOT is complementary to structured pruning (width reduction): combining depth reduction with width reduction could yield even more efficient compression.
3. The side effects of the regularization merit further investigation — does the 1-Lipschitz constraint affect model robustness on out-of-distribution data?
4. The preliminary results on generative models (DiT) are highly promising and warrant validation at larger scales.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Hierarchical Refinement: Optimal Transport to Infinity and Beyond](../../ICML2025/others/hierarchical_refinement_optimal_transport_to_infinity_and_beyond.md)
- [\[NeurIPS 2025\] Estimation of Stochastic Optimal Transport Maps](../../NeurIPS2025/others/estimation_of_stochastic_optimal_transport_maps.md)
- [\[NeurIPS 2025\] Bispectral OT: Dataset Comparison using Symmetry-Aware Optimal Transport](../../NeurIPS2025/others/bispectral_ot_dataset_comparison_using_symmetry-aware_optimal_transport.md)
- [\[ICML 2025\] Lightspeed Geometric Dataset Distance via Sliced Optimal Transport](../../ICML2025/others/lightspeed_geometric_dataset_distance_via_sliced_optimal_transport.md)
- [\[ACL 2025\] Quantifying Lexical Semantic Shift via Unbalanced Optimal Transport](../../ACL2025/others/quantifying_lexical_semantic_shift_via_unbalanced_optimal_transport.md)

</div>

<!-- RELATED:END -->
