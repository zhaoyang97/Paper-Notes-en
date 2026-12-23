---
title: >-
  [Paper Note] Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering
description: >-
  [NeurIPS 2026][Interpretability][Sparse Autoencoders (SAEs)] This paper introduces Visual Sparse Steering (VS2), shifting Sparse Autoencoders (SAEs) from passive post-hoc interpretability tools into an actionable downstream intervention space by amplifying active sparse features to steer frozen CLIP embeddings with under 0.1% compute overhead, supported by a closed-form centroid-deviation interpretation and an FVU-based reliability fallback gate.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Sparse Autoencoders (SAEs)"
  - "Visual Steering"
  - "Vision-Language Models"
  - "Test-Time Adaptation"
  - "Reconstruction-vs-Task Saliency Gap"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering

**Conference**: NeurIPS 2026  
**arXiv**: [2506.01247](https://arxiv.org/abs/2506.01247)  
**Area**: Interpretability  
**Keywords**: Sparse Autoencoders (SAEs), Visual Steering, Vision-Language Models, Test-Time Adaptation, Reconstruction-vs-Task Saliency Gap  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/)  

## TL;DR
This paper introduces Visual Sparse Steering (VS2), shifting Sparse Autoencoders (SAEs) from passive post-hoc interpretability tools into an actionable downstream intervention space by amplifying active sparse features to steer frozen CLIP embeddings with under 0.1% compute overhead, supported by a closed-form centroid-deviation interpretation and an FVU-based reliability fallback gate.

## Background & Motivation
Sparse Autoencoders (SAEs) have emerged as a premier framework in mechanistic interpretability for disentangling polysemantic neural activations into sparse, human-interpretable features. In foundation models, SAE latents are conventionally treated as passive objects of analysis—employed strictly for inspecting internal representations, identifying active concepts, or evaluating visual polysemanticity. However, whether these disentangled sparse features can transcend post-hoc inspection to serve as an actionable, reliable intervention space for downstream vision tasks has remained an open, unaddressed question.

Adapting frozen vision-language models like CLIP at inference time presents a steep trade-off between supervision requirements and computational efficiency. Conventional test-time adaptation (TTA) methods, such as Test-Time Prompt Tuning (TPT) and its variants, rely on entropy minimization over multiple augmented views, necessitating iterative backpropagation loops through large encoders that inflate test-time compute by more than an order of magnitude. Conversely, representation engineering and steering vector methods are computationally lightweight, but strictly require curated positive and negative anchor pairs or explicit contrastive supervision. SAEs, which are trained purely on unlabeled activations, inherently uncover the model's intrinsic sparse geometric directions without external supervision. Yet, a fundamental tension remains: **Can unsupervised sparse features learned purely for activation reconstruction reliably and safely guide downstream classification at test time without labels or contrastive pairs?**

This work resolves this tension by exploring label-free visual steering via SAEs. The authors discover that while directly substituting representations with SAE reconstructions injects reconstruction noise and degrades accuracy, amplifying the active sparse features and decoding the induced difference effectively suppresses dataset-wide background commonalities while boosting instance-specific discriminative cues. **Core idea: train a top-k SAE on unlabeled activations and uniformly amplify active sparse features at test time to construct an instance-specific steering vector (VS2), which acts as closed-form centroid-deviation steering with an FVU-calibrated reliability gate for safe zero-shot classification.**

## Method

### Overall Architecture
VS2 (Visual Sparse Steering) derives per-instance steering directions directly from the internal activation geometry of a frozen CLIP vision encoder without updating encoder weights, performing test-time gradient steps, or accessing contrastive pairs. The method takes the input image's [CLS] token activation, passes it through an offline-trained top-$k$ SAE to identify the active sparse features, applies an amplification factor $\gamma > 1$, decodes the induced change to eliminate the static centering bias, and rescales the steered embedding to preserve the original $L_2$ norm.

The entire inference pipeline adds only a single forward projection through the lightweight SAE encoder and decoder, requiring negligible compute overhead. The detailed pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image x<br/>Extract CLS Token from Frozen CLIP Encoder"] --> B["1. Top-k Sparse Feature Encoding<br/>Subtract static bias & extract active codes c"]
    B --> C["2. Sparse Amplification & Decoded Difference<br/>Compute unbiased steering offset v"]
    C --> D{"3. FVU Reliability Gate<br/>Evaluate per-sample reconstruction error FVU(x)"}
    D -->|FVU <= Threshold: Reliable| E["4. Centroid-Deviation Steering & Norm Alignment<br/>x_hat = NormAlign(x + lambda * v)"]
    D -->|FVU > Threshold: Unreliable| F["Fallback Mechanism: Revert to zero-shot CLIP x"]
    E --> G["Zero-Shot Classification<br/>Cosine similarity against text prompt embeddings"]
    F --> G
```

### Key Designs

**1. Active Sparse Feature Amplification and Decoded Difference: Pure Incremental Steering**

Standard steering vector techniques build task directions by computing the mean difference between explicitly curated positive and negative examples, an approach infeasible in unsupervised single-instance test-time settings. VS2 instead utilizes the non-zero activations of an offline top-$k$ SAE. Given an input CLS token activation $\mathbf{x} \in \mathbb{R}^d$, the SAE encoder extracts a high-dimensional sparse code $\mathbf{c} \in \mathbb{R}^n$:
$$\mathbf{c} = \text{TopK}_k\left(\mathbf{W}_{\text{enc}}(\mathbf{x} - \mathbf{b}_{\text{pre}})\right)$$
where the active support $\mathbb{S}_k(\mathbf{x}) = \{i : c_i \neq 0\}$ has cardinality $k$. Directly replacing $\mathbf{x}$ with its SAE reconstruction $\tilde{\mathbf{x}} = D_c(\mathbf{c}) = \mathbf{W}_{\text{dec}}\mathbf{c} + \mathbf{b}_{\text{pre}}$ degrades downstream classification because the reconstruction error is injected directly into the representation. VS2 circumvents this by amplifying the active features by $\gamma > 1$ and decoding the difference:
$$\mathbf{v} = D_c(\gamma \mathbf{c}) - D_c(\mathbf{c}) = (\gamma - 1)\mathbf{W}_{\text{dec}}\mathbf{c} = (\gamma - 1)\sum_{i \in \mathbb{S}_k(\mathbf{x})} c_i \mathbf{d}_i$$
where $\mathbf{d}_i$ is the $i$-th column of the decoder dictionary $\mathbf{W}_{\text{dec}}$. The subtraction cancels the static bias $\mathbf{b}_{\text{pre}}$, yielding a pure directional offset composed solely of the active sparse bases. The steered representation is scaled by intensity $\lambda > 0$ and projected back to the original Euclidean norm:
$$\hat{\mathbf{x}} = (\mathbf{x} + \lambda \mathbf{v}) \frac{\|\mathbf{x}\|_2}{\|\mathbf{x} + \lambda \mathbf{v}\|_2}$$
Norm rescaling ensures scale invariance and compatibility with downstream zero-shot text-prompt matching.

**2. Centroid-Deviation Geometric Decomposition and Faithfulness Guarantee: Grounding the Steering Mechanism**

To understand why amplifying unsupervised reconstruction features improves classification, Proposition 3.1 establishes a closed-form geometric equivalence. Defining the per-sample reconstruction residual $\mathbf{\epsilon}(\mathbf{x}) = \tilde{\mathbf{x}} - \mathbf{x}$ and the fraction of variance unexplained $\text{FVU}(\mathbf{x}) = \|\mathbf{\epsilon}(\mathbf{x})\|_2^2 / \|\mathbf{x} - \bm{\mu}\|_2^2$, with effective scale $\alpha = \lambda(\gamma - 1)$, the unnormalized steered embedding satisfies:
$$\mathbf{x} + \lambda \mathbf{v} = \mathbf{x} + \alpha(\mathbf{x} - \mathbf{b}_{\text{pre}}) + \alpha \mathbf{\epsilon}(\mathbf{x})$$
with residual magnitude bounded exactly by $\|\alpha \mathbf{\epsilon}(\mathbf{x})\|_2 = \alpha \sqrt{\text{FVU}(\mathbf{x})} \|\mathbf{x} - \bm{\mu}\|_2$. This algebraic relation delivers three primary insights: first, because $\mathbf{b}_{\text{pre}}$ converges to the population mean $\bm{\mu}$, the vector $(\mathbf{x} - \mathbf{b}_{\text{pre}})$ points along the deviation from the dataset centroid. Steering away from the centroid dampens shared, uninformative background and common textures while highlighting instance-specific discriminative traits; second, while $\gamma$ is a scalar, each active basis $\mathbf{d}_i$ is naturally weighted by its activation strength $c_i$; third, VS2 preserves the original embedding $\mathbf{x}$ and ingests the residual only at scale $\alpha$, maintaining a signal-to-noise ratio of approximately $1/\sqrt{\text{FVU}(\mathbf{x})}$.

**3. FVU-Based Reliability Gate: Guarding Against Distribution Shift**

When an SAE trained on one domain is deployed on out-of-distribution (OOD) test inputs, poor reconstruction fidelity can distort the sparse basis alignment and harm accuracy. Guided by the theoretical residual bound, the noise in the steering direction is dictated by $\text{FVU}(\mathbf{x})$. VS2 introduces an unsupervised reliability gate: if the per-sample $\text{FVU}(\mathbf{x})$ exceeds a calibrated threshold $\tau$, steering is disabled and the model reverts to zero-shot CLIP; otherwise, steering is safely executed. The threshold $\tau$ is calibrated without downstream labels by taking a quantile $q$ (e.g., $q=0.95$) of the FVU distribution on an unlabeled training split, providing an automated fallback mechanism under severe domain shifts.

**4. Selective Amplification Upper Bound: Exposing the Reconstruction-vs-Task Saliency Gap (VS2++)**

Uniform amplification treats all active sparse features equally, yet features salient for input reconstruction (e.g., background textures, lighting) do not necessarily align with features required for class discrimination. To benchmark the headroom of task-aligned feature selection, the authors introduce VS2++ as a controlled diagnostic tool. Using DINOv2, the top-50 nearest neighbors $\mathbb{N}(\mathbf{x}_q)$ are retrieved from an unlabeled training corpus and partitioned into pseudo-positive ($\mathbb{S}^+$) and pseudo-negative ($\mathbb{S}^-$) groups based on agreement with the query's CLIP pseudo-label. The contrastive steering direction is computed as:
$$\bar{\mathbf{v}} = (\gamma - 1)\mathbf{W}_{\text{dec}}\left(\frac{1}{|\mathbb{S}^+|}\sum_{\mathbf{x}_i \in \mathbb{S}^+} \mathbf{c}_i - \frac{1}{|\mathbb{S}^-|}\sum_{\mathbf{x}_j \in \mathbb{S}^-} \mathbf{c}_j\right)$$
VS2++ selectively upweights features consistently shared within the predicted class neighborhood while suppressing confounder features. The marked performance gap between VS2 and oracle VS2++ quantitatively isolates the reconstruction-vs-task saliency gap.

### A Worked Example
Consider an input test image from CIFAR-100 belonging to the class `tractor`:
1. **Initial Misclassification**: Due to low resolution ($32\times 32$) and dominating agricultural field background, baseline zero-shot CLIP predicts `lawn mower`, with minimal logit margin between the two classes.
2. **Sparse Decomposition**: The final-layer [CLS] activation $\mathbf{x} \in \mathbb{R}^{512}$ is passed through the top-64 SAE (hidden dimension 3,072). Subtracting the learned centroid $\mathbf{b}_{\text{pre}}$ isolates 64 active sparse latent units containing both grass background features and distinct tractor chassis/wheel patterns.
3. **Decoded Steering**: Using $\gamma = 1.5$ and $\lambda = 2.1$, the difference $\mathbf{v} = 0.5 \sum_{i \in \mathbb{S}_{64}} c_i \mathbf{d}_i$ is constructed. Common environmental features shared across the dataset are attenuated via centroid subtraction, leaving distinctive mechanical features dominant.
4. **Gating and Normalization**: The sample yields $\text{FVU}(\mathbf{x}) = 0.22$, well below the threshold $\tau_{0.95} = 0.45$, passing the reliability gate. The steered vector is rescaled to preserve $\|\mathbf{x}\|_2$.
5. **Recovery**: Cosine similarity against `"a photo of a tractor"` increases substantially, flipping the prediction from `lawn mower` to `tractor` (+25.0% absolute per-class gain).

### Loss & Training
SAEs are trained completely unsupervised on unlabelled CLS token embeddings of the frozen CLIP vision encoder across training splits using MSE reconstruction loss:
$$\mathcal{L}_{\text{SAE}} = \mathbb{E}_{\mathbf{x} \sim p_{\text{train}}}\left[\|\mathbf{x} - \tilde{\mathbf{x}}\|_2^2\right] = \mathbb{E}_{\mathbf{x} \sim p_{\text{train}}}\left[\left\|\mathbf{x} - \left(\mathbf{W}_{\text{dec}}\text{TopK}_k(\mathbf{W}_{\text{enc}}(\mathbf{x} - \mathbf{b}_{\text{pre}})) + \mathbf{b}_{\text{pre}}\right)\right\|_2^2\right]$$
- **Architectural Specs**: $4\times$ expansion factor (latent dimension $n = 3,072$). Sparsity is set to $k=64$ for ViT-B/32 and $k=256$ for ViT-B/16. Dead latents are pruned if unactivated across 100 steps.
- **Optimization**: Linear warmup from a learning rate of $5 \times 10^{-4}$ using the EleutherAI sparsify library.
- **PASS Extension (Prototype-Aligned Sparse Steering, Appendix L)**: When labels are accessible during SAE pretraining, an auxiliary prototype alignment loss $\mathcal{L} = \mathcal{L}_{\text{recon}} + w_{\text{aux}}\|\mathbf{z}_i - \bar{\mathbf{z}}_{\text{class}(i)}\|_2^2$ ($w_{\text{aux}}=0.8$) penalizes latent deviation from the class centroid, narrowing the task saliency gap.

## Key Experimental Results

### Main Results
The table below reports zero-shot Top-1 accuracy (%) across CIFAR-100, CUB-200, and Tiny-ImageNet for ViT-B/32 and ViT-B/16 backbones across baseline and steering variants:

| Regime | Method | CIFAR-100 (B/32) | CIFAR-100 (B/16) | CUB-200 (B/32) | CUB-200 (B/16) | Tiny-IN (B/32) | Tiny-IN (B/16) |
|---|---|---|---|---|---|---|---|
| **Zero-Shot Baseline** | $\text{CLIP}_{\text{ZS}}$ | 61.07 (+0.00) | 63.96 (+0.00) | 51.76 (+0.00) | 55.06 (+0.00) | 56.64 (+0.00) | 61.08 (+0.00) |
| **Reconstruction / Ablation** | $\text{SAE}_{\text{REC}}^{\text{A}}$ (All layers) | 58.01 (-3.06) | 64.05 (+0.09) | 47.45 (-4.31) | 51.81 (-3.25) | 30.56 (-26.08) | 52.96 (-8.12) |
| | $\text{SAE}_{\text{REC}}^{\text{F}}$ (Final layer) | 58.22 (-2.85) | 63.42 (-0.54) | 48.08 (-3.68) | 51.43 (-3.63) | 36.33 (-20.31) | 54.84 (-6.24) |
| | $\text{SAE}_{\text{REC}}^{\text{F}+\gamma}$ (Amplified recon) | 62.69 (+1.62) | 66.81 (+2.85) | 49.41 (-2.35) | 53.28 (-1.78) | 39.49 (-17.15) | 58.81 (-2.27) |
| **Unsupervised Steering** | **VS2 (Ours)** | **64.52 (+3.45)** | **68.08 (+4.12)** | **52.69 (+0.93)** | **56.14 (+1.08)** | **58.14 (+1.50)** | **62.92 (+1.84)** |
| **Pseudo-Label Steering** | CLIP Steering | 77.22 (+16.15) | 78.97 (+15.01) | 47.89 (-3.87) | 53.95 (-1.11) | 74.06 (+17.42) | 76.79 (+15.71) |
| | VS2++ (Pseudo-label) | 77.11 (+16.04) | 79.14 (+15.18) | 52.81 (+1.05) | 57.02 (+1.96) | 72.12 (+15.48) | 76.92 (+15.84) |
| **Oracle Upper Bounds** | Weighted RAG | 76.43 (+15.36) | 69.78 (+5.82) | 58.32 (+6.56) | 60.65 (+5.59) | 72.53 (+15.89) | 67.84 (+6.75) |
| | CLIP Steering (Oracle) | 81.85 (+20.78) | 84.12 (+20.16) | 56.42 (+4.66) | 61.51 (+6.45) | 80.38 (+23.74) | 84.07 (+22.99) |
| | VS2++ (Oracle) | **81.95 (+20.88)** | **85.40 (+21.44)** | **58.84 (+7.08)** | **61.91 (+6.85)** | **73.27 (+16.63)** | **81.55 (+20.47)** |

Inference compute comparison on CLIP ViT-B/32:
- **Zero-shot CLIP**: 8.7295 GFLOPs, 4.3623 GMACs, 87.46M parameters ($1.0\times$).
- **TPT (Shu et al., 2022)**: 63 augmentations $\times$ 4 optimization steps $\approx 9.807$ TFLOPs per sample (**$\approx 16.6\times$ test-time overhead**), achieving 64.09% on CIFAR-100.
- **VS2 (Ours)**: 8.7342 GFLOPs, 4.3647 GMACs, 92.18M parameters (**$<0.1\%$ additional compute**), achieving 64.52% on CIFAR-100 with zero test-time backpropagation.

### Ablation Study: FVU-Gated Fallback Under Distribution Shift
Evaluating a Generalized SAE (trained on the union of CIFAR-100, CUB-200, and Tiny-ImageNet) transferred across in-distribution and six out-of-distribution (OOD) benchmarks with varying quantile gating thresholds:

| Split | Dataset | CLIP ZS | VS2 (Target SAE) | VS2 (Gen. SAE, Ungated) | VS2 + FVU (q=0.90) | VS2 + FVU (q=0.95) | VS2 + FVU (q=0.99) |
|---|---|---|---|---|---|---|---|
| **In-Dist** | CIFAR-100 | 61.07 | 64.52 | 64.63 | 64.27 (99.93%) | 64.62 (99.97%) | 64.63 (100.0%) |
| | CUB-200 | 51.76 | 52.69 | 48.81 (-2.95) | 51.76 (0.00%) | 51.76 (0.04%) | 51.79 (0.62%) |
| | Tiny-ImageNet | 56.64 | 58.14 | 59.73 | 59.29 (85.00%) | 58.44 (92.16%) | 58.65 (98.63%) |
| **OOD** | Aircraft | 24.87 | 27.69 | 18.57 (-6.30) | 24.87 (0.00%) | 24.87 (0.00%) | 24.87 (0.09%) |
| | Food101 | 80.72 | 81.20 | 81.06 | 80.72 (0.00%) | 80.71 (0.02%) | 80.70 (0.89%) |
| | Flower102 | 63.70 | 64.81 | 64.11 | 63.70 (0.11%) | 63.72 (1.32%) | 64.34 (22.72%) |
| | Caltech101 | 78.53 | 80.95 | 79.72 | 78.44 (2.30%) | 78.52 (5.51%) | 78.76 (23.82%) |
| | SUN | 51.79 | 54.80 | 45.78 (-6.01) | 51.80 (0.11%) | 51.80 (0.49%) | 51.92 (6.97%) |
| | EuroSAT | 31.61 | 34.65 | 30.76 (-0.85) | 30.39 (54.20%) | 31.39 (63.15%) | 31.57 (85.52%) |

### Key Findings
- **Reconstruction Fails; Additive Steering Succeeds**: Directly replacing the CLS token with its SAE reconstruction causes severe performance drops across all datasets (up to -26.08% on Tiny-ImageNet), whereas VS2's additive difference formulation consistently achieves improvements ranging from +0.93% to +4.12%.
- **Robust Hyperparameter Tolerance**: In grid searches over amplification $\gamma$ and magnitude $\lambda$, optimal performance occupies a wide plateau along $\lambda \cdot \gamma \in [2, 3]$, indicating that VS2 is free from brittle tuning.
- **FVU Gating Guarantees Safe Fallback**: On shifted distributions where the Generalized SAE suffers high reconstruction error (e.g., Aircraft, dropping to 18.57% ungated), the FVU gate with $q=0.95$ drops coverage to 0.00%, fully recovering the 24.87% baseline accuracy without negative transfer.
- **The Reconstruction-vs-Task Saliency Gap**: Oracle VS2++ achieves massive gains (up to +21.44% on CIFAR-100, reaching 85.40%), demonstrating that rich discriminative directions exist within the SAE dictionary, but selecting the task-critical subset remains the central barrier.

## Highlights & Insights
- **From Interpretability to Intervention**: Moves SAE research from passive observation to an active, zero-supervision control space for foundation vision models, proving that mechanistic dictionary learning directly yields actionable downstream utility.
- **Centroid-Deviation Geometry**: Derives a rigorous closed-form proof showing that amplifying sparse activations mathematically performs centroid-deviation steering, geometrically explaining why unsupervised interventions can sharpen discriminative representations.
- **Internal Reliability Diagnosis via FVU**: Establishes an unsupervised safety mechanism derived from the SAE's reconstruction residual bound, offering a principled model-internal reliability metric absent from standard representation engineering pipelines.

## Limitations & Future Work
- **Offline Prerequisite**: Requires training a top-$k$ SAE on activations representative of the target distribution beforehand; although training compute is low (0.014 GFLOPs per sample with cached activations), it is not completely training-free.
- **Reconstruction Bias**: The unsupervised MSE loss inherently prioritizes reconstruction saliency over task discriminability. Exploring weakly-supervised alignment or multi-prototype guidance (PASS) is an essential future avenue.
- **Compounding Multi-Layer Error**: Steering across multiple layers simultaneously causes error accumulation and drops accuracy (e.g., from 68.08% down to 59.36% when steering the last three layers).

## Related Work & Insights
- **vs. Representation Engineering (Turner et al., 2023; Zou et al., 2023)**: Conventional steering vectors rely on supervised contrastive anchor pairs; VS2 derives per-instance steering directions purely from the input's own unsupervised SAE activation support.
- **vs. Test-Time Prompt Tuning (TPT, Shu et al., 2022; C-TPT, Yoon et al., 2024)**: TPT incurs massive computational costs ($\approx 16.6\times$ inference FLOPs) due to iterative backpropagation over multiple augmented views; VS2 achieves comparable or superior accuracy in a single forward pass with $<0.1\%$ additional compute.
- **vs. Lexical Concept Steering (SpLiCE, Bhalla et al., 2024)**: SpLiCE relies on a predefined external dictionary of 10,000 LAION text concepts; VS2 learns intrinsic visual geometry without external vocabularies and outperforms SpLiCE by nearly 9% on CIFAR-100 (64.52% vs. 55.57%).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Repurposes SAEs from interpretability to downstream visual steering; elegant centroid-deviation formulation)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (9 datasets, 2 backbones, TTA efficiency benchmarks, OOD reliability gating, and fine-grained per-class breakdowns)
- Writing Quality: ⭐⭐⭐⭐⭐ (Crisp mathematical exposition, insightful geometric intuition, and rigorous theoretical bounds)
- Value: ⭐⭐⭐⭐⭐ (Provides an actionable, efficient foundation for deploying SAEs in vision models and bridging interpretability with downstream control)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Graph-Regularized Sparse Autoencoders for LLM Safety Steering](https://en.papernotes.org/NeurIPS2026/interpretability/graph-regularized_sparse_autoencoders_for_llm_safety_steering/)
- [\[NeurIPS 2026\] Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve.md)
- [\[NeurIPS 2026\] Beyond Steering Vector: Flow-based Activation Steering for Inference-time Interventions in LLMs](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow_based_activation_steering_for_inference_time_interve/)
- [\[ECCV 2026\] Evaluating the Interpretability of Sparse Autoencoders with Concept Annotations](https://en.papernotes.org/ECCV2026/interpretability/evaluating_the_interpretability_of_sparse_autoencoders_with_concept_annotations/)
- [\[NeurIPS 2026\] Mechanistic Interpretability with Sparse Autoencoder Neural Operators](https://en.papernotes.org/NeurIPS2026/interpretability/mechanistic_interpretability_with_sparse_autoencoder_neural_operators/)

</div>

<!-- RELATED:END -->
