---
title: >-
  [Paper Note] One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection
description: >-
  [NeurIPS 2026][Object Detection][Anomaly Detection] Reveals that text encoders merely generate classification and segmentation weights, proposing a language-free multi-scale decoupled framework UniADet that decouples task and hierarchical feature weights with only 0.002M parameters, achieving SOTA on 14 benchmarks across industrial and medical domains.
tags:
  - NeurIPS 2026
  - Object Detection
  - Anomaly Detection
  - Language-Free Foundation Models
  - Vision Transformers
date: 2026-10-31
content_hash: 260105552uniadet
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/object_detection/one_language-free_foundation_model_is_enough_for_universal_vision_anomaly_detect/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/object_detection/one_language-free_foundation_model_is_enough_for_universal_vision_anomaly_detect/) for clean math rendering, diagrams, and cross-venue search.

# One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection

**Conference**: NeurIPS 2026  
**arXiv**: [2601.05552](https://arxiv.org/abs/2601.05552)  
**OpenReview**: [https://openreview.net/forum?id=tLTO6bWhaB](https://openreview.net/forum?id=tLTO6bWhaB)  
**Code**: [https://github.com/gaobb/UniADet](https://github.com/gaobb/UniADet)  
**Area**: Object Detection  
**Keywords**: Anomaly Detection, Language-Free Foundation Models, Decoupled Classification and Segmentation, Zero-Shot & Few-Shot Generalization, Feature Manifold Decoupling  
**Web**: [https://en.papernotes.org/NeurIPS2026/object_detection/one_language-free_foundation_model_is_enough_for_universal_vision_anomaly_detect/](https://en.papernotes.org/NeurIPS2026/object_detection/one_language-free_foundation_model_is_enough_for_universal_vision_anomaly_detect/)  

## TL;DR
Uncovering that the text encoder in vision-language anomaly detection fundamentally serves only to derive decision weights for anomaly classification and segmentation, this paper introduces UniADet, an embarrassingly simple language-free universal anomaly detection framework that completely decouples task weights and multi-scale hierarchical feature weights, achieving state-of-the-art performance across 14 industrial and medical benchmarks with merely 0.002M learnable parameters and outperforming full-shot methods in few-shot settings.

## Background & Motivation
Universal visual anomaly detection (AD) aims to identify abnormal images and delineate anomalous pixel regions in open, dynamic environments without requiring dataset-specific fine-tuning on the target domain. Recent years have seen rapid development driven by vision-language models (VLMs) such as CLIP, which utilize handcrafted or learnable text prompts to steer anomaly localization. However, existing VLM-based methods typically suffer from cumbersome prompt engineering, intricate vision-language adaptation architectures, and complex training schedules. This not only incurs heavy computational overhead and model complexity, but also fundamentally binds the detector to multimodal architectures, preventing direct transfer to more capable pure vision self-supervised foundation models like DINOv2 and DINOv3.

A closer inspection of the underlying mechanics of vision-language AD reveals a critical insight: the text encoder's sole functional role is mapping "normal" and "abnormal" concept prompts into decision weight vectors that are evaluated against global image tokens and local patch tokens via cosine similarity. If the language module merely acts as a generator of static decision hyperplanes, the massive text encoder and delicate prompt tuning are inherently non-essential. Furthermore, existing methods conventionally enforce a single shared weight matrix across both global image-level classification and local pixel-level segmentation, as well as across multi-level hierarchical layers. In practice, global image tokens and local patch tokens—as well as shallow and deep Transformer blocks—exhibit fundamentally distinct feature manifolds, and forcing them to share weights induces severe optimization conflict and sub-optimal cross-domain generalization.

This paper tackles the problem by challenging the necessity of language supervision in visual anomaly detection, aiming to unlock the full potential of pure vision foundation models while resolving representation manifold conflicts. **Core idea: The text encoder in vision-language anomaly detection essentially acts as a decision weight generator, which can be entirely replaced by directly learned task-decoupled weights; by completely decoupling global classification from local segmentation and assigning independent weights across multi-scale hierarchical feature layers, an embarrassingly simple, language-free universal anomaly detector (UniADet) with only 0.002M parameters seamlessly adapts to both pure vision and multimodal foundation models.**

## Method

### Overall Architecture
UniADet adopts an elegant architecture consisting of a frozen foundation model backbone and lightweight decoupled task weights. Given an input query image, a pre-trained vision backbone (supporting CLIP, DINOv2, or DINOv3, kept completely frozen throughout) extracts multi-level representations across selected Transformer blocks. At each layer, the global image token and local patch tokens are fed into independent classification weights and segmentation weights, directly yielding image-level anomaly probabilities and pixel-level anomaly heatmaps via cosine similarity and Softmax. For few-shot settings requiring normal reference images, a multi-scale non-parametric memory bank stores normal patch representations to compute nearest-neighbor distances, which are adaptively fused with the zero-shot predictions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query Image Xq"] --> B["Frozen Foundation Vision Backbone<br/>Extract multi-level tokens"]
    B --> C["Hierarchical & Task Decoupling<br/>Independent weights Wcls and Wseg"]
    C --> D["Zero-Shot Prediction Aggregation<br/>Image score yz and anomaly map Yz"]
    A -.->|Few-Shot Setting| E["Multi-Scale Normal Reference Memory Bank<br/>K normal samples patch NN retrieval"]
    E --> F["Few-Shot Anomaly Map Yf and Score yf"]
    D --> G["Adaptive Dual-Branch Prediction Fusion<br/>Zero-shot and few-shot weighted integration"]
    F --> G
    G --> H["Final Output: Image Classification & Pixel Segmentation"]
```

### Key Designs

**1. Language-Free Formulation and Direct Weight Learning: Eliminating the Text Encoder**
Standard CLIP-based approaches rely on a text encoder $\mathcal{T}(\boldsymbol{\theta}_t; T_i)$ to map prompts into decision weights $W \in \mathbb{R}^{d \times 2}$. UniADet demonstrates that this is mathematically equivalent to learning two prototype vectors for normal and anomalous classes. Consequently, the weights are directly parameterized as learnable embeddings $W \leftarrow T_l$, dispensing entirely with text encoders, manual prompt engineering, and visual/textual adaptation layers. With the visual backbone $\mathcal{F}$ held strictly frozen, only the lightweight prototype weights are updated via backpropagation. This shrinks the learnable parameter count to approximately 0.002M (a 300$\times$ to 10,000$\times$ reduction compared to prior adapters) and enables effortless plug-and-play compatibility with purely visual self-supervised backbones such as DINOv2 and DINOv3.

**2. Decoupling Classification and Segmentation: Mitigating Global-Local Manifold Divergence**
In Vision Transformers, the global image token $\boldsymbol{x}_q$ (e.g., CLS token or pooled feature) captures overall semantic context, whereas local patch tokens $F_q$ encode fine-grained spatial and texture details. Empirical t-SNE analysis demonstrates that their feature manifolds and optimal separation hyperplanes differ markedly. Enforcing a single shared weight $W$ across both objectives forces a compromise that harms both tasks. UniADet explicitly decouples the decision matrix into distinct classification weights $W_{cls} \in \mathbb{R}^{d \times 2}$ and segmentation weights $W_{seg} \in \mathbb{R}^{d \times 2}$:
$$\hat{Y}_{z} = \text{Softmax}\big(\langle W_{seg}, F_{q}\rangle / \tau\big), \quad \hat{y}_{z} = \text{Softmax}\big(\langle W_{cls}, \boldsymbol{x}_{q}\rangle / \tau\big)$$
where $\langle\cdot\rangle$ denotes cosine similarity and $\tau > 0$ is a temperature hyperparameter. This decoupling removes optimization interference between global and dense local representations.

**3. Decoupling Hierarchical Features: Adapting Across Feature Scales**
Different layers of deep networks capture varying semantic hierarchies, spanning low-level textures to high-level semantics, and naturally reside on disparate manifold spaces. UniADet extends the decoupling principle to the layer dimension, learning independent classification weights $W_{cls}^l$ and segmentation weights $W_{seg}^l$ for each of the $L$ selected Transformer blocks:
$$\hat{Y}_{z}^l = \text{Softmax}\big(\langle W_{seg}^l, F_{q}^l\rangle / \tau\big), \quad \hat{y}_{z}^l = \text{Softmax}\big(\langle W_{cls}^l, \boldsymbol{x}_{q}^l\rangle / \tau\big)$$
This formulation permits shallow layers to focus on fine pixel-level defect details while allowing deeper blocks to govern holistic structural judgments, without cross-layer manifold interference.

**4. Multi-Scale Few-Shot Memory Bank and Dual Prediction Fusion: Capturing Relational Anomalies**
While zero-shot detection excels at identifying universal textural defects, it is inherently limited when detecting defects defined solely in reference to nominal samples (e.g., missing components or inverted polarity). UniADet addresses this without test-time retraining by constructing a training-free multi-scale memory bank $M^l$ from $K$ normal images. For each query patch $F_q^l(i, j)$, its few-shot anomaly score is derived via the nearest-neighbor cosine distance $\hat{Y}_f^l(i, j) = \min_{m_k^l \in M^l}(1 - \langle F_q^l(i, j), m_k^l \rangle)$. Predictions across layers are averaged and convexly blended with zero-shot outputs:
$$\hat{Y}_f \leftarrow (1 - \lambda_f)\hat{Y}_z + \lambda_f \hat{Y}_f, \quad \hat{y}_f \leftarrow (1 - \lambda_p)\hat{y}_z + \lambda_p \max_{i, j}(\hat{Y}_f(i, j))$$
with balancing factors set to $\lambda_f = \lambda_p = 0.5$ by default, harmonizing semantic anomaly detection with reference comparison.

### Loss & Training
During training, the visual backbone remains frozen while only the layer-wise decoupled weights $\{W_{cls}^l\}$ and $\{W_{seg}^l\}$ are optimized. Global image-level classification is supervised via standard cross-entropy loss, while patch-level segmentation is trained using a linear combination of Focal loss and Dice loss to address extreme foreground-background class imbalance. To bolster multi-scale context learning, a Class-Aware Augmentation (CAA) strategy is applied, combining Grid Mosaic and Grid Cropping to preserve normal-to-anomaly sample balance. The model is trained solely on an auxiliary source partition (e.g., VisA test set) and evaluated zero-shot/few-shot on target benchmarks without target-domain parameter updates.

## Key Experimental Results

### Main Results
UniADet is evaluated on 14 real-world benchmarks spanning industrial inspection (MVTec, VisA, BTAD, DTD, KSDD, Real-IAD) and medical diagnosis (HeadCT, BrainMRI, Br35H, ISIC, ColonDB, ClinicDB, Endo, Kvasir). Representative zero-shot results are summarized below:

| Benchmark / Domain | Metric | UniADet (DINOv3) | Bayes-PFL (SOTA ZS) | AdaptCLIP (SOTA ZS) | Gain |
|--------------------|--------|-----------------|---------------------|---------------------|------|
| Industrial Mean (6 datasets) | Image AUROC / AUPR | 91.7 / 88.3 | 88.4 / 85.3 | 89.6 / 90.2 | +2.1% AUROC (vs AdaptCLIP) |
| Industrial Mean (6 datasets) | Pixel AUROC / AUPR | 97.2 / 47.4 | 95.5 / 40.2 | 95.2 / 43.5 | +7.2% AUPR (vs Bayes-PFL) |
| Real-IAD (Large Industrial) | Image AUROC / AUPR | 81.2 / 79.3 | 70.0 / 65.8 | 74.2 / 70.8 | +7.0% AUROC (vs AdaptCLIP) |
| Real-IAD (Large Industrial) | Pixel AUROC / AUPR | 97.5 / 41.6 | 96.5 / 27.6 | 94.9 / 28.2 | +13.4% AUPR (vs AdaptCLIP) |
| Medical Mean (8 datasets) | Pixel AUROC / AUPR | 91.7 / 63.2 | 87.7 / 56.5 | 86.0 / 54.1 | +6.7% AUPR (vs Bayes-PFL) |
| Complexity & Latency | Learnable Params / Latency | 0.002M / 41.9ms | 27.0M / 154.9ms | 0.6M / 57.5ms | >10,000× fewer params, 3.7× faster |

In the few-shot (1-shot) industrial setting, UniADet (DINOv3) achieves 95.6% Image AUROC and 98.5% Pixel AUROC (60.1% P-AUPR), substantially outpacing WinCLIP+ (87.4% / 95.5%) and AdaptCLIP (92.5% / 96.7%). Under the 4-shot regime on Real-IAD, UniADet attains 90.3% Image AUROC, outperforming full-shot state-of-the-art models including Dinomaly (89.3%) and UniAD (83.0%).

### Ablation Study
Ablations on MVTec and VisA assess the individual impact of Decoupling Classification and Segmentation (DCS), Decoupling Hierarchical Features (DHF), and Class-Aware Augmentation (CAA):

| Config | DCS | DHF | CAA | Shot | MVTec (I-AUROC / P-AUPR) | VisA (I-AUROC / P-AUPR) | Note |
|--------|:---:|:---:|:---:|:----:|-------------------------|------------------------|------|
| Baseline (shared weight) | ✗ | ✗ | ✗ | 0 | 85.4 / 36.4 | 77.9 / 26.1 | Text encoder removed; single weight shared across tasks & layers |
| + DCS (task decoupling) | ✓ | ✗ | ✗ | 0 | 91.8 / 38.3 | 85.9 / 27.2 | Decoupled Wcls and Wseg; substantially resolves task conflict |
| + DHF (layer decoupling) | ✓ | ✓ | ✗ | 0 | 92.2 / 40.7 | 86.0 / 27.6 | Layer-specific weights match multi-level manifold distributions |
| Full model (+ CAA) | ✓ | ✓ | ✓ | 0 | 92.4 / 42.8 | 88.0 / 28.0 | Class-aware contextual augmentation provides further boost |
| w/ Random Augmentation | ✓ | ✓ | random | 0 | 91.3 / 41.5 | 87.5 / 26.6 | Class-agnostic random sampling disturbs contextual consistency |
| Full model (1-shot) | ✓ | ✓ | ✓ | 1 | 95.9 / 54.6 | 91.3 / 32.5 | 1-shot normal memory bank provides substantial performance gain |

### Key Findings
- **Task Decoupling is the Primary Driver**: Decoupling global classification from local segmentation (Line 1 vs Line 0) yields dramatic improvements, elevating Image AUROC from 85.4% to 91.8% on MVTec (+6.4%) and from 77.9% to 85.9% on VisA (+8.0%), proving that global and local manifold competition was the core performance bottleneck.
- **Pure Vision Foundation Models Excel over CLIP**: Transitioning to DINOv2 / DINOv3 within this language-free framework produces a 5% to 7% boost in industrial Pixel AUPR and achieves 63.2% Pixel AUPR on medical benchmarks, demonstrating that self-supervised representations encode denser spatial details than language-supervised features.
- **Hierarchical Layer Aggregation**: Progressively incorporating shallower blocks (from {24} up to {12, 15, 18, 21, 24}) drives MVTec Pixel AUPR monotonically from 35.4% to 42.8%, highlighting the indispensable value of low-level geometric cues for fine defect localization.

## Highlights & Insights
- **Occam's Razor in Foundational Vision**: Challenges the recent trend of stacking complex text prompt engineering and multimodal adapters by demonstrating that the text encoder merely acts as a decision hyperplane generator, which can be learned directly with far fewer parameters.
- **Principled Manifold Alignment**: Identifies the inherent geometric discrepancy between global image tokens and local patch tokens in Vision Transformers, resolving optimization interference via orthogonal task-weight decoupling.
- **Broad Transferability**: The concept of language-free task and layer decoupling provides an efficient, lightweight blueprint for other open-world dense prediction tasks (e.g., open-vocabulary segmentation, camouflage detection, quality inspection).

## Limitations & Future Work
- **Author-Acknowledged Limitations**: In zero-shot settings without nominal reference images, detecting purely relational structural anomalies (e.g., missing parts or misaligned components) remains challenging.
- **Potential Constraints**: Nearest-neighbor patch retrieval in the memory bank scales quadratically with test image spatial resolution, introducing memory footprints during high-resolution few-shot inference; moreover, weight tuning still relies on an auxiliary dataset (e.g., VisA).
- **Future Directions**: Exploring self-supervised weight initialization without anomalous training samples, as well as incorporating spatial structural constraints to improve relational anomaly detection.

## Related Work & Insights
- **vs AnomalyCLIP / AdaCLIP / Bayes-PFL**: Prior VLM methods require CLIP text encoders and multi-megabyte prompt adaptation networks. UniADet discards the text encoder, slashes learnable parameters by over 10,000$\times$, and enables direct adoption of pure vision foundation models like DINOv3.
- **vs UniVAD**: UniVAD ensembles five foundation models (RAM, Grounding DINO, SAM, CLIP, DINOv2); UniADet matches its few-shot accuracy using only a single frozen vision backbone.
- **vs WinCLIP+ / PatchCore**: Builds upon non-parametric nearest-neighbor memory banks, but uniquely fuses zero-shot decoupled predictions with reference distances, significantly reducing false positive alarms in complex textures.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rethinks the VLM anomaly detection paradigm, reveals the hyperplane essence of text encoders, and designs a clean language-free framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 14 industrial and medical benchmarks, rigorously covering zero-shot, few-shot, and full-shot settings.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive motivation, clear technical formulation, and convincing experimental analysis.
- Value: ⭐⭐⭐⭐⭐ Outstanding balance of theoretical insight and practical efficiency, offering ultra-fast inference and minimal footprint for edge deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] One-for-More: Continual Diffusion Model for Anomaly Detection](../../CVPR2025/object_detection/one-for-more_continual_diffusion_model_for_anomaly_detection.md)
- [\[CVPR 2026\] VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer](../../CVPR2026/object_detection/visualad_language-free_zero-shot_anomaly_detection_via_vision_transformer.md)
- [\[AAAI 2026\] Beyond Boundaries: Leveraging Vision Foundation Models for Source-Free Object Detection](../../AAAI2026/object_detection/beyond_boundaries_leveraging_vision_foundation_models_for_so.md)
- [\[CVPR 2026\] Foundation Model Priors Enhance Object Focus in Feature Space for Source-Free Object Detection](../../CVPR2026/object_detection/foundation_model_priors_enhance_object_focus_in_feature_space_for_source-free_ob.md)
- [\[AAAI 2026\] Harnessing Vision-Language Models for Time Series Anomaly Detection](../../AAAI2026/object_detection/harnessing_vision-language_models_for_time_series_anomaly_detection.md)

</div>

<!-- RELATED:END -->
