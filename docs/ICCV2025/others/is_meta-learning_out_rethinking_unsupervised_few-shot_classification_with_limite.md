---
title: >-
  [Paper Note] Is Meta-Learning Out? Rethinking Unsupervised Few-Shot Classification with Limited Entropy
description: >-
  [ICCV 2025][meta-learning] This paper introduces an *entropy-constrained supervision setting* to establish a fair comparison framework between meta-learning and Whole-Class Training (WCT). It theoretically demonstrates that meta-learning yields tighter generalization bounds, and reveals its advantages in label noise robustness and suitability for heterogeneous tasks. Building on these insights, the proposed MINO framework achieves state-of-the-art performance on unsupervised…
tags:
  - "ICCV 2025"
  - "meta-learning"
  - "few-shot classification"
  - "unsupervised learning"
  - "generalization bound"
  - "label noise robustness"
date: 2026-05-08
content_hash: bab18993bd67d41f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICCV2025/others/is_meta-learning_out_rethinking_unsupervised_few-shot_classification_with_limite/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICCV2025/others/is_meta-learning_out_rethinking_unsupervised_few-shot_classification_with_limite/) for clean math rendering, diagrams, and cross-venue search.

# Is Meta-Learning Out? Rethinking Unsupervised Few-Shot Classification with Limited Entropy

**Conference**: ICCV 2025
**arXiv**: [2509.13185](https://arxiv.org/abs/2509.13185)  
**Code**: None  
**Area**: Other
**Keywords**: meta-learning, few-shot classification, unsupervised learning, generalization bound, label noise robustness  
**Web**: [https://en.papernotes.org/ICCV2025/others/is_meta-learning_out_rethinking_unsupervised_few-shot_classification_with_limite/](https://en.papernotes.org/ICCV2025/others/is_meta-learning_out_rethinking_unsupervised_few-shot_classification_with_limite/)  

## TL;DR

This paper introduces an *entropy-constrained supervision setting* to establish a fair comparison framework between meta-learning and Whole-Class Training (WCT). It theoretically demonstrates that meta-learning yields tighter generalization bounds, and reveals its advantages in label noise robustness and suitability for heterogeneous tasks. Building on these insights, the proposed MINO framework achieves state-of-the-art performance on unsupervised few-shot and zero-shot tasks.

## Background & Motivation

Meta-learning is a powerful paradigm for few-shot tasks, yet recent studies suggest that embedding models trained with simple **Whole-Class Training (WCT)** strategies can match or even surpass meta-learning in few-shot classification. This raises a fundamental question: does the bi-level optimization and episodic task construction of meta-learning actually help?

However, existing comparisons overlook a critical **unfairness**:
- WCT requires discriminating among all classes (e.g., 1,628 classes in Omniglot), consuming far more annotation resources than meta-training (which uses only 5 classes per episode).
- Under the same dataset and computational budget, the **annotation costs** are fundamentally unequal.

The authors argue that annotation is inherently an **entropy-reduction** process and that fair comparison requires an equal entropy budget.

Limitations of prior theoretical work:
1. Although generalization bounds for meta-learning exist, a direct comparison with WCT under a unified framework is absent.
2. Existing theory cannot explain why theoretical advantages contradict empirical results.
3. Theoretical guidance on the applicability of meta-learning to unsupervised settings is lacking.

## Method

### Overall Architecture

The contributions of this paper are organized into three levels:
1. **Theoretical framework**: Using uniform stability theory, generalization bounds for meta-learning and WCT are derived and compared under the entropy-constrained setting.
2. **Insight discovery**: Two key advantages of meta-learning are identified — higher entropy utilization efficiency and robustness to label noise.
3. **MINO method**: An unsupervised meta-learning framework integrating DBSCAN-based heterogeneous task construction, dynamic heads, and a stability meta-scaler.

### Key Designs

1. **Entropy-Constrained Supervision Setting**: Given dataset size $m$, number of classes $C$, and annotation entropy cost $H$, the expected number of correctly labeled samples is:

$$m' = \frac{m}{C} e^{H/m}, \quad H \in [0, m\log C]$$

When $H \to m\log C$, $m' \to m$, recovering fully supervised training; when $H \to 0$, $m' \to m/C$, equivalent to an unsupervised setting with random labels.

Under this framework, the generalization error bound for WCT is:
$$R_{gen}(\mathbf{A}) \leq 2\beta + (4m\beta+M)\sqrt{\frac{C_1 \ln(1/\delta)}{2me^{H/m}}}$$

The generalization error bound for meta-learning is:
$$R_{gen}(\boldsymbol{\mathcal{A}}) \leq 2\beta+2\tilde\beta + (4n\tilde\beta+M)\sqrt{\frac{kC_2^2\ln(1/\delta)}{2me^{H/m}}}$$

**Core corollary**: When $C_2^2 \cdot k < C_1$, meta-learning yields a tighter upper bound. For 5-way 1-shot Omniglot: $C_2^2 \cdot k = 50 \ll C_1 = 1628$, a condition easily satisfied.

2. **DBSCAN-Based Heterogeneous Task Construction**: Conventional meta-learning generates homogeneous episodes via fixed K-means clustering (fixed number of ways), which tends to cause meta-overfitting. MINO employs DBSCAN for adaptive cluster partitioning, naturally producing episodes with varying numbers of ways. Combined with a grouping classification trick, dynamic heads partition the classifier layer according to the cluster count $C_2$ provided by DBSCAN. Pseudo-labels are generated by the pretrained body network $f_{\theta^b}$ combined with DBSCAN:

$$\tilde{y} = f_b \circ f_{\theta^c}(x), \quad \bar{y} = f_{\theta^b} \circ f_{\theta^h}(x)$$

Inner-loop loss: $L_{inner}(f_{\theta_i}, T_i^s) = \sum_{x \in T_i^s} L(f_{\theta_i^h} \circ f_{\theta_i^b}(x), f_{\theta_i^h} \circ f_c(x))$

3. **Stability Meta-Scaler**: Based on the observation that in meta-learning, the representation stability of the "head" (L4) is sensitive to noise while the "body" (L0–L3) remains stable — a natural property of bi-level optimization. SVCCA is used to measure representation stability as an adaptive scaler:

$$\sigma_i = SVCCA(f_{\theta'_t}(T_i), f_{\theta'_{t-1}}(T_i))$$

The meta-update becomes: $f_\phi = f_\phi - \frac{\eta}{n}\nabla_\phi \sum_{i=1}^n \sigma_i L_{meta}(f_{\theta'_i}, T_i^q)$

When severe noise in a task causes head instability, $\sigma_i$ automatically down-weights the gradient contribution of that task.

### Loss & Training

- Inner loop: cross-entropy loss (pseudo-labels vs. predictions), learning rate $\alpha = 0.05$, 5 inner-loop steps.
- Outer loop: cross-entropy loss on the query set, learning rate $\eta = 0.001$, meta-batch size 8.
- DBSCAN: min_samples=15, eps=1.0.
- 30,000 epochs; results averaged over 5 independent runs with standard deviations reported.
- Excessively small clusters are discarded to prevent sampling-bias overfitting.

## Key Experimental Results

### Main Results

**Unsupervised Few-Shot Classification (Accuracy %)**:

| Method | Omniglot 5w1s | Omniglot 20w5s | Mini-IN 5w1s | Mini-IN 5w5s | Tiered-IN 5w1s | Tiered-IN 5w5s |
|--------|--------------|----------------|-------------|-------------|----------------|----------------|
| CACTUs-MA-DC | 67.98 | 87.07 | 39.11 | 53.40 | 41.00 | 55.26 |
| UMTRA | 82.97 | 94.84 | 39.14 | 49.21 | 41.03 | 51.07 |
| PsCo | 93.25 | 97.56 | 42.90 | 54.87 | 44.79 | 56.73 |
| Meta-GMVAE | 93.81 | 96.85 | 41.78 | 54.15 | 43.67 | 56.01 |
| **MINO** | **93.75** | **97.71** | **44.73** | **60.38** | **46.95** | **62.14** |
| MAML (supervised) | 94.46 | 98.83 | 46.81 | 62.13 | 48.70 | 63.99 |

MINO outperforms the second-best method PsCo by an average of 2.85% and approaches the supervised MAML upper bound.

### Ablation Study

| Configuration | Omniglot 5w1s | Omniglot 5w5s | CIFAR-100 | STL-10 |
|--------------|--------------|--------------|-----------|--------|
| Full MINO | **93.81** | **96.85** | **42.34** | **58.74** |
| W/O DBSCAN (K-means) | 87.12 | 92.67 | 37.58 | 52.27 |
| W/O meta-learning (WCT) | 74.32 | 90.91 | 32.37 | 47.75 |
| W/O meta-scaler | 91.56 | 94.12 | 40.19 | 56.84 |

**Label Noise Robustness (Omniglot 5w1s)**:

| Method | 0% Noise | 15% Noise | 30% Noise |
|--------|---------|----------|----------|
| WCT | 94.51 | 82.44 | 64.65 |
| ANIL | 94.35 | 91.72 | 80.59 |
| MAML | 94.46 | 91.58 | 80.72 |

Meta-learning loses only ~14 points under 30% noise, whereas WCT loses ~30 points.

### Key Findings

1. **Theoretical validation**: Experiments support Corollary 1 — as $C_2$ and $k$ increase, the advantage of meta-learning diminishes and converges toward WCT.
2. **Mechanism of bi-level optimization**: The effect of label noise is confined to the task-specific "head," while the body representation remains stable (as shown by SVCCA analysis).
3. **Heterogeneous tasks are beneficial**: Dynamic Head Model (DHM) outperforms Static Head Model (SHM) by 0.41% on Omniglot 5–20-way tasks and by 2.46% on Mini-ImageNet.
4. **MINO is insensitive to hyperparameters**: Performance remains stable for eps $\in [10, 20]$ and min_samples $\in [0.5, 1.5]$.
5. **3D few-shot classification**: MAML also outperforms WCT on ModelNet40 and ShapeNetCore, generalizing the findings to 3D domains.

## Highlights & Insights

- **Fair comparison framework**: The entropy-constrained setting unifies the comparison between meta-learning and WCT from an information-theoretic perspective.
- **Vindication of meta-learning**: Meta-learning is not ineffective; prior comparisons were unfair due to unequal annotation resource consumption.
- **Unsupervised-friendly**: Meta-learning's robustness to label noise makes it naturally well-suited for unsupervised tasks that rely on pseudo-labels as supervision.
- **SVCCA as a diagnostic tool**: Analyzing noise propagation pathways through representation stability carries both theoretical significance and practical utility.

## Limitations & Future Work

- The theoretical analysis relies on the uniform stability assumption ($\beta \sim o(1/\sqrt{m})$), which may not be tight for deep networks.
- Although MINO is insensitive to DBSCAN's eps and min_samples, these remain hyperparameters without an adaptive tuning mechanism.
- Validation is limited to image classification; extension to language, reinforcement learning, and other domains remains unexplored.
- The computational overhead of SVCCA may be substantial for large-scale models.
- Unsupervised zero-shot results, while improved, still lag behind supervised methods by a considerable margin (e.g., 43.34% vs. the potential supervised upper bound on CIFAR-100).

## Related Work & Insights

- The key distinction from unsupervised meta-learning methods such as CACTUs and UMTRA is that MINO simultaneously addresses both pseudo-label noise and task homogeneity.
- The entropy-constrained setting can be generalized to fair comparisons between other learning paradigms (e.g., self-supervised vs. supervised learning).
- The stability meta-scaler concept is transferable to any meta-learning scenario involving noisy labels.
- The condition $C_2^2 \cdot k < C_1$ is easily satisfied under common few-shot settings, providing theoretical confidence in meta-learning.

## Rating

- **Novelty**: ⭐⭐⭐⭐ The entropy-constrained comparison framework is original; however, MINO itself is primarily a combination of existing techniques.
- **Experimental Thoroughness**: ⭐⭐⭐⭐⭐ Covers theory, multiple datasets, ablations, noise analysis, 3D extension, and hyperparameter sensitivity.
- **Writing Quality**: ⭐⭐⭐⭐ Theoretical derivations are rigorous and experiments are well-organized, though some notation requires cross-referencing.
- **Value**: ⭐⭐⭐⭐ Provides important contributions to the theoretical understanding of meta-learning and its unsupervised applications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Data-Centric Meta-Learning for Robust Few-Shot Generalization](../../CVPR2026/others/data-centric_meta-learning_for_robust_few-shot_generalization.md)
- [\[ICCV 2025\] Doodle Your Keypoints: Sketch-Based Few-Shot Keypoint Detection](doodle_your_keypoints_sketch-based_few-shot_keypoint_detection.md)
- [\[CVPR 2026\] Graph Attention Prototypical Network for Robust Few-Shot Classification](../../CVPR2026/others/graph_attention_prototypical_network_for_robust_few-shot_classification.md)
- [\[CVPR 2026\] Hyperbolic Defect Feature Synthesis for Few-Shot Defect Classification](../../CVPR2026/others/hyperbolic_defect_feature_synthesis_for_few-shot_defect_classification.md)
- [\[ICCV 2025\] EDFFDNet: Towards Accurate and Efficient Unsupervised Multi-Grid Image Registration](edffdnet_towards_accurate_and_efficient_unsupervised_multi-grid_image_registrati.md)

</div>

<!-- RELATED:END -->
